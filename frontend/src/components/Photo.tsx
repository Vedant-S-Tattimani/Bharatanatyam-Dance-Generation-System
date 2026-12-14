import type { PhotoCredit } from '@/lib/types';
import { photoSrc } from '@/lib/photos';

interface PhotoProps {
  photo: PhotoCredit;
  className?: string;
  imageClassName?: string;
  caption?: boolean;
  credit?: boolean;
  priority?: boolean;
  sizes?: string;
  objectPosition?: string;
  frame?: boolean;
}

export function Photo({
  photo,
  className = '',
  imageClassName = '',
  caption = false,
  credit = true,
  priority = false,
  sizes,
  objectPosition = '50% 35%',
  frame = true,
}: PhotoProps) {
  return (
    <figure className={`photo ${className}`.trim()}>
      <div className={frame ? 'photo__frame' : ''}>
        <img
          className={`photo__img ${imageClassName}`.trim()}
          src={photoSrc(photo)}
          width={photo.width}
          height={photo.height}
          alt={photo.alt}
          loading={priority ? 'eager' : 'lazy'}
          decoding="async"
          fetchPriority={priority ? 'high' : 'auto'}
          sizes={sizes}
          style={{ objectPosition }}
        />
      </div>
      {(caption || credit) && (
        <figcaption className="photo__caption">
          {caption && <span className="photo__title">{photo.caption}</span>}
          {credit && (
            <span className="photo__credit">
              Photograph by {photo.artist} ·{' '}
              <a href={photo.licenseUrl} target="_blank" rel="noreferrer">
                {photo.license}
              </a>
              {' · '}
              <a href={photo.source} target="_blank" rel="noreferrer">
                Source
              </a>
            </span>
          )}
        </figcaption>
      )}
    </figure>
  );
}
