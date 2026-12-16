"""The API can keep a local soundtrack without storing an uploaded video."""
from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
import app.main as app_module


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Requires FFmpeg")
@pytest.mark.parametrize("with_audio", [True, False])
def test_video_upload_keeps_soundtrack_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_audio: bool):
    root=tmp_path/"repository"
    output=tmp_path/"output"
    root.mkdir()
    source=tmp_path/"stage-proof.mp4"
    cmd=[shutil.which("ffmpeg"),"-hide_banner","-loglevel","error","-f","lavfi","-i","color=black:size=96x64:rate=10"]
    if with_audio:
        cmd+=["-f","lavfi","-i","sine=frequency=440:sample_rate=22050"]
    cmd+=["-t","0.5","-c:v","mpeg4",str(source)]
    subprocess.run(cmd,check=True,capture_output=True,timeout=15)
    monkeypatch.setattr(app_module,"load_catalogue",lambda *_:{"units":[{"unit_id":"fixture"}]})
    from app.audio.analyzer import _extract_audio_to_wav

    def analyze(path: Path, **_):
        extracted=tmp_path/"decoded.wav"
        _extract_audio_to_wav(path,extracted,22050)
        sound,sr=sf.read(extracted)
        return {"tala":"Adi","beats":[],"duration_s":len(sound)/sr},sound,sr
    monkeypatch.setattr(app_module,"analyze_audio",analyze)
    monkeypatch.setattr(app_module,"plan_choreography",lambda **_:{"timeline":[],"frames":[],"duration_s":.5})
    monkeypatch.setattr(app_module,"_generation_response",lambda job,_:{"job_id":job["job_id"]})
    monkeypatch.setattr(app_module,"_summary_from_job",lambda job_id,data:{"job_id":job_id})
    cat=root/"data"/"catalogue"/"catalogue.json"
    cat.parent.mkdir(parents=True)
    cat.write_text("{}",encoding="utf8")

    with TestClient(app_module.create_app(root=root,output_dir=output)) as client:
        response=client.post("/api/choreography/generate",files={"file":(source.name,source.read_bytes(),"video/mp4")},data={"use_demucs":"false"})
        if not with_audio:
            assert response.status_code==422,response.text
            assert "no readable audio track" in response.json()["detail"]
            assert list(output.iterdir())==[]
            return
        assert response.status_code==200,response.text
        job_id=response.json()["job_id"]
        job_dir=output/job_id
        assert sorted(p.name for p in job_dir.iterdir())==["source.wav"]
        audio=client.get(f"/api/media/{job_id}/source")
        assert audio.status_code==200
        assert audio.headers["content-type"] in ("audio/wav","audio/x-wav")
        assert audio.content[:4]==b"RIFF"
        data,sr=sf.read(job_dir/"source.wav")
        assert sr==22050 and .4<len(data)/sr<.6
        assert float(np.max(np.abs(data)))>.05
