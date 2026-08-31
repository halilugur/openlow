import React from 'react';
import { useTheme } from '../../hooks/useTheme';

export const Footer: React.FC = () => {
  const { theme } = useTheme();
  const currentYear = new Date().getFullYear();

  return (
    <footer
      className={`transition-colors duration-200 ${
        theme === 'dark'
          ? 'bg-gray-900 text-gray-400 border-gray-800'
          : 'bg-gray-50 text-gray-600 border-gray-200'
      } border-t mt-20`}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8 mb-8">
          {/* About */}
          <div>
            <h3 className={`font-semibold mb-4 ${theme === 'dark' ? 'text-white' : 'text-gray-900'}`}>
              Updates Portal
            </h3>
            <p className="text-sm leading-relaxed">
              Discover the latest updates from Films, News, Technology, Inventions, Anime, and more.
              Stay informed with our curated content.
            </p>
          </div>

          {/* Categories */}
          <div>
            <h3 className={`font-semibold mb-4 ${theme === 'dark' ? 'text-white' : 'text-gray-900'}`}>
              Categories
            </h3>
            <ul className="space-y-2 text-sm">
              <li><a href="#films" className="hover:text-blue-500 transition-colors">Films</a></li>
              <li><a href="#news" className="hover:text-blue-500 transition-colors">News</a></li>
              <li><a href="#tech" className="hover:text-blue-500 transition-colors">Technology</a></li>
              <li><a href="#inventions" className="hover:text-blue-500 transition-colors">Inventions</a></li>
            </ul>
          </div>

          {/* More */}
          <div>
            <h3 className={`font-semibold mb-4 ${theme === 'dark' ? 'text-white' : 'text-gray-900'}`}>
              More
            </h3>
            <ul className="space-y-2 text-sm">
              <li><a href="#anime" className="hover:text-blue-500 transition-colors">Anime</a></li>
              <li><a href="#misc" className="hover:text-blue-500 transition-colors">Miscellaneous</a></li>
              <li><a href="#trending" className="hover:text-blue-500 transition-colors">Trending</a></li>
              <li><a href="#popular" className="hover:text-blue-500 transition-colors">Popular</a></li>
            </ul>
          </div>

          {/* Social & Legal */}
          <div>
            <h3 className={`font-semibold mb-4 ${theme === 'dark' ? 'text-white' : 'text-gray-900'}`}>
              Legal
            </h3>
            <ul className="space-y-2 text-sm">
              <li><a href="#privacy" className="hover:text-blue-500 transition-colors">Privacy Policy</a></li>
              <li><a href="#terms" className="hover:text-blue-500 transition-colors">Terms of Service</a></li>
              <li><a href="#contact" className="hover:text-blue-500 transition-colors">Contact Us</a></li>
              <li><a href="#feedback" className="hover:text-blue-500 transition-colors">Send Feedback</a></li>
            </ul>
          </div>
        </div>

        {/* Divider */}
        <div className={`border-t ${theme === 'dark' ? 'border-gray-800' : 'border-gray-200'} pt-8`}>
          <div className="flex flex-col md:flex-row justify-between items-center gap-4">
            <p className="text-sm">
              &copy; {currentYear} Updates Portal. All rights reserved.
            </p>
            <p className="text-sm">
              Made with <span className="text-red-500">❤</span> for information enthusiasts
            </p>
          </div>
        </div>
      </div>
    </footer>
  );
};
