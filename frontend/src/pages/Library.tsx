import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { ArrowDown, ArrowUpRight, Search, SlidersHorizontal } from 'lucide-react';
import { Button } from '@/components/Button';
import { Photo } from '@/components/Photo';
import { Reveal } from '@/components/Reveal';
import { Eyebrow, EmptyState, ErrorBlock, LoadingBlock, Toggle } from '@/components/ui';
import { UnitDialog } from '@/library/UnitDialog';
import { PoseFigure } from '@/library/PoseFigure';
import { getCatalogueUnits } from '@/lib/api';
import { errorMessage, formatTime, prettyAdavu } from '@/lib/format';
import { performanceTwoPhoto } from '@/lib/photos';
import type { CatalogueUnit, CatalogueWithUnits } from '@/lib/types';

type SortKey = 'family' | 'duration' | 'beats';

const PAGE_SIZE = 18;

export default function Library() {
  const [searchParams, setSearchParams] = useSearchParams();
  const family = searchParams.get('family') ?? 'all';

  const [includeUnconfirmed, setIncludeUnconfirmed] = useState(false);
  const [data, setData] = useState<CatalogueWithUnits | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  const [query, setQuery] = useState('');
  const deferredQuery = useDeferredValue(query);
  const [sort, setSort] = useState<SortKey>('family');
  const [visible, setVisible] = useState(PAGE_SIZE);
  const [selected, setSelected] = useState<CatalogueUnit | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    getCatalogueUnits(includeUnconfirmed, controller.signal)
      .then((payload) => {
        setData(payload);
        setLoading(false);
      })
      .catch((cause: unknown) => {
        if (cause instanceof DOMException && cause.name === 'AbortError') return;
        setError(errorMessage(cause));
        setLoading(false);
      });
    return () => controller.abort();
  }, [includeUnconfirmed, reloadKey]);

  useEffect(() => {
    setVisible(PAGE_SIZE);
  }, [deferredQuery, family, sort, includeUnconfirmed]);

  const familyCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const unit of data?.units ?? []) {
      counts.set(unit.adavu, (counts.get(unit.adavu) ?? 0) + 1);
    }
    return counts;
  }, [data]);

  const families = useMemo(
    () => Array.from(familyCounts.keys()).sort((a, b) => a.localeCompare(b)),
    [familyCounts],
  );

  const filtered = useMemo(() => {
    const units = data?.units ?? [];
    const needle = deferredQuery.trim().toLowerCase();
    const matches = units.filter((unit) => {
      if (family !== 'all' && unit.adavu !== family) return false;
      if (!needle) return true;
      return (
        unit.adavu.toLowerCase().includes(needle) ||
        unit.source_stem.toLowerCase().includes(needle) ||
        unit.unit_id.toLowerCase().includes(needle) ||
        prettyAdavu(unit.adavu).toLowerCase().includes(needle)
      );
    });
    return [...matches].sort((a, b) => {
      if (sort === 'duration') return a.duration_s - b.duration_s || a.adavu.localeCompare(b.adavu);
      if (sort === 'beats') return a.beat_count - b.beat_count || a.adavu.localeCompare(b.adavu);
      return a.adavu.localeCompare(b.adavu) || a.duration_s - b.duration_s;
    });
  }, [data, deferredQuery, family, sort]);

  const setFamily = (value: string) => {
    const next = new URLSearchParams(searchParams);
    if (value === 'all') next.delete('family');
    else next.set('family', value);
    setSearchParams(next, { replace: true });
  };

  const resetFilters = () => {
    setQuery('');
    setSort('family');
    const next = new URLSearchParams(searchParams);
    next.delete('family');
    setSearchParams(next, { replace: true });
  };

  const shown = filtered.slice(0, visible);
  const remaining = Math.max(0, filtered.length - shown.length);
  const totalUnits = data?.units.length ?? 0;
  const familyTotal = familyCounts.size;
  const quality = data?.quality_rules;

  return (
    <div className="library-page">
      <section className="library-head shell" aria-labelledby="library-title">
        <Reveal className="library-head__copy">
          <Eyebrow>[ 02 ] / Catalogue</Eyebrow>
          <h1 className="display-1" id="library-title">
            Movement
            <br />
            <em>library.</em>
          </h1>
          <p className="section__lede">
            Search recorded adavu phrases by family. Open a phrase to compare its poses, duration, beat count and hand coverage.
          </p>
          <div className="library-head__stats" aria-label="Catalogue figures">
            <div>
              <span className="library-stat__value">{data ? filtered.length.toLocaleString() : '—'}</span>
              <span className="library-stat__label">matching phrases</span>
            </div>
            <div>
              <span className="library-stat__value">{data ? familyTotal : '—'}</span>
              <span className="library-stat__label">adavu families</span>
            </div>
            <div>
              <span className="library-stat__value">
                {data ? data.confirmed_units.toLocaleString() : '—'}
              </span>
              <span className="library-stat__label">confirmed in catalogue</span>
            </div>
          </div>
        </Reveal>
        <Reveal className="library-head__media" delay={0.08}>
          <Photo
            photo={performanceTwoPhoto}
            credit={false}
            priority
            sizes="(max-width: 760px) 92vw, 44vw"
            objectPosition="50% 30%"
          />
        </Reveal>
      </section>

      <section className="shell library-body" aria-labelledby="catalogue-heading">
        <div className="library-toolbar">
          <div className="library-toolbar__top">
            <div className="search-field">
              <label className="visually-hidden" htmlFor="library-search">Search phrases</label>
              <Search size={16} aria-hidden="true" />
              <input
                id="library-search"
                type="search"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search family, source, or unit ID"
                autoComplete="off"
              />
            </div>
            <div className="select-field">
              <label htmlFor="family-filter">Family</label>
              <select
                id="family-filter"
                value={family}
                onChange={(event) => setFamily(event.target.value)}
              >
                <option value="all">All families · {totalUnits}</option>
                {family !== 'all' && !families.includes(family) && (
                  <option value={family}>{prettyAdavu(family)}</option>
                )}
                {families.map((name) => (
                  <option key={name} value={name}>
                    {prettyAdavu(name)} · {familyCounts.get(name) ?? 0}
                  </option>
                ))}
              </select>
            </div>
            <div className="select-field">
              <label htmlFor="sort-filter">Sort</label>
              <select
                id="sort-filter"
                value={sort}
                onChange={(event) => setSort(event.target.value as SortKey)}
              >
                <option value="family">Family</option>
                <option value="duration">Shortest first</option>
                <option value="beats">Fewest beats</option>
              </select>
            </div>
          </div>

          <div className="library-toolbar__bottom">
            <Toggle
              checked={includeUnconfirmed}
              onChange={setIncludeUnconfirmed}
              label="Include unconfirmed phrases"
              description="Show takes the catalogue's quality rules have not confirmed."
            />
            {quality && (
              <p className="library-toolbar__rule">
                <SlidersHorizontal size={14} aria-hidden="true" />
                Quality floor: ≥{quality.min_segment_s.toFixed(1)} s · ≥
                {Math.round(quality.min_hand_ratio * 100)}% hand coverage · scale CV ≤
                {' '}{quality.max_scale_cv.toFixed(2)}
              </p>
            )}
          </div>
        </div>

        <div className="library-body__head">
          <h2 className="library-body__title" id="catalogue-heading">
            {family === 'all' ? 'All recorded phrases' : prettyAdavu(family)}
          </h2>
          <p className="library-body__count" aria-live="polite">
            {loading && !data ? 'Loading the catalogue…' : `${filtered.length.toLocaleString()} results`}
          </p>
        </div>

        {error && (
          <ErrorBlock
            title="The catalogue could not be loaded"
            message={error}
            onRetry={() => setReloadKey((key) => key + 1)}
          />
        )}

        {!error && loading && !data && (
          <>
            <LoadingBlock title="Reading the catalogue" message="Boundary poses and beat times are loading from the engine." />
            <div className="unit-grid" aria-hidden="true">
              {Array.from({ length: 8 }, (_, index) => (
                <div className="unit-card unit-card--skeleton" key={index}>
                  <div className="skeleton skeleton--pose" />
                  <div className="skeleton skeleton--line" />
                  <div className="skeleton skeleton--line skeleton--short" />
                </div>
              ))}
            </div>
          </>
        )}

        {!error && data && filtered.length === 0 && (
          <EmptyState
            icon={<Search size={20} />}
            title="No phrases match those filters"
            message="Try a different family, a shorter search, or include unconfirmed takes."
            action={
              <Button variant="secondary" onClick={resetFilters}>
                Clear filters
              </Button>
            }
          />
        )}

        {!error && data && filtered.length > 0 && (
          <>
            <div
              className={`unit-grid${loading ? ' is-updating' : ''}`}
              aria-busy={loading}
            >
              {shown.map((unit, index) => (
                <article className="unit-card" key={unit.unit_id}>
                  <button
                    type="button"
                    className="unit-card__button"
                    aria-label={`Inspect ${prettyAdavu(unit.adavu)} from ${unit.source_stem}, ${formatTime(unit.duration_s)}`}
                    aria-haspopup="dialog"
                    onClick={() => setSelected(unit)}
                  />
                  <div className="unit-card__pose">
                    <span className="unit-card__index" aria-hidden="true">[ {String(index + 1).padStart(3, '0')} ]</span>
                    <ArrowUpRight className="unit-card__arrow" size={17} aria-hidden="true" />
                    <PoseFigure pose={unit.start_pose} label={`Boundary pose for ${prettyAdavu(unit.adavu)}`} />
                    {!unit.confirmed && <span className="unit-card__flag">Unconfirmed</span>}
                  </div>
                  <div className="unit-card__body">
                    <h3 className="unit-card__family">{prettyAdavu(unit.adavu)}</h3>
                    <p className="unit-card__source">{unit.source_stem}</p>
                    <dl className="unit-card__meta">
                      <div><dt>Length</dt><dd>{formatTime(unit.duration_s)}</dd></div>
                      <div><dt>Beats</dt><dd>{unit.beat_count}</dd></div>
                      <div><dt>Hands</dt><dd>{Math.round(Math.min(unit.left_hand_ratio, unit.right_hand_ratio) * 100)}%</dd></div>
                    </dl>
                  </div>
                </article>
              ))}
            </div>

            <div className="library-more">
              {remaining > 0 ? (
                <Button
                  variant="secondary"
                  onClick={() => setVisible((count) => count + PAGE_SIZE)}
                  trailingIcon={<ArrowDown size={15} />}
                >
                  Show {Math.min(PAGE_SIZE, remaining)} more
                </Button>
              ) : (
                <p className="library-more__end">
                  End of the list · {filtered.length.toLocaleString()} phrases shown
                </p>
              )}
            </div>
          </>
        )}
      </section>

      <UnitDialog
        unit={selected}
        open={selected !== null}
        onClose={() => setSelected(null)}
        onFilterFamily={setFamily}
      />
    </div>
  );
}
