import { Route, Routes } from 'react-router-dom';
import { Layout } from '@/components/Layout';
import About from '@/pages/About';
import Landing from '@/pages/Landing';
import Library from '@/pages/Library';
import NotFound from '@/pages/NotFound';
import Studio from '@/pages/Studio';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Landing />} />
        <Route path="studio" element={<Studio />} />
        <Route path="library" element={<Library />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
