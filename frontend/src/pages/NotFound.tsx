import { Link } from 'react-router-dom';
import { ArrowLeft, ArrowUpRight } from 'lucide-react';
import { Button } from '@/components/Button';
import { Eyebrow } from '@/components/ui';

export default function NotFound() {
  return (
    <section className="not-found shell" aria-labelledby="not-found-title">
      <div className="not-found__body">
        <Eyebrow>[ 404 ] / Off the stage</Eyebrow>
        <h1 className="display-1" id="not-found-title">
        Page
        <br />
        <em>not found.</em>
        </h1>
        <p className="section__lede">
        The page you asked for does not exist. The studio, the movement library, and the method
        notes are all still where they should be.
        </p>
        <div className="not-found__actions">
        <Button to="/" icon={<ArrowLeft size={15} />}>
          Return home
        </Button>
        <Link to="/studio" className="text-link">
          Open the studio <ArrowUpRight size={14} aria-hidden="true" />
        </Link>
        </div>
      </div>
      <div className="not-found__panel" aria-hidden="true"><span>404</span></div>
    </section>
  );
}
