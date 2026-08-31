import React, { useState, useMemo } from 'react';
import { useParams, Link, useNavigate } from 'react-router-dom';
import { ArrowLeft } from '@phosphor-icons/react';
import { useTheme } from '../../hooks/useTheme';
import { sampleUpdates, CATEGORY_INFO } from '../../data/sampleData';
import type { UpdateCategory, SortOption } from '../../types/updates';
import { Card } from '../common/Card';
import { SearchBar } from '../common/SearchBar';

export const CategoryPage: React.FC = () => {
  const { theme } = useTheme();
  const { category } = useParams<{ category: string }>();
  const navigate = useNavigate();
  const [searchQuery, setSearchQuery] = useState('');
  const [sortBy, setSortBy] = useState<SortOption>('latest');

  const categoryId = (category as UpdateCategory) || 'films';
  const categoryInfo = CATEGORY_INFO[categoryId];

  const filteredUpdates = useMemo(() => {
    if (!categoryInfo) return [];
    let results = sampleUpdates.filter((u) => u.category === categoryId);

    // Filter by search query
    if (searchQuery) {
      const query = searchQuery.toLowerCase();
      results = results.filter(
        (update) =>
          update.title.toLowerCase().includes(query) ||
          update.description.toLowerCase().includes(query) ||
          update.tags.some((tag) => tag.toLowerCase().includes(query))
      );
    }

    // Sort
    switch (sortBy) {
      case 'trending':
        results.sort((a, b) => {
          if (a.trending !== b.trending) return b.trending ? 1 : -1;
          return b.views - a.views;
        });
        break;
      case 'popular':
        results.sort((a, b) => b.views - a.views);
        break;
      case 'latest':
      default:
        results.sort((a, b) => b.date.getTime() - a.date.getTime());
        break;
    }

    return results;
  }, [searchQuery, sortBy, categoryId, categoryInfo]);

  if (!categoryInfo) {
    return (
      <div
        className={`min-h-screen flex items-center justify-center ${
          theme === 'dark' ? 'bg-gray-950' : 'bg-gray-50'
        }`}
      >
        <div className="text-center">
          <h1 className={`text-2xl font-bold mb-4 ${
            theme === 'dark' ? 'text-white' : 'text-gray-900'
          }`}>
            Category not found
          </h1>
          <Link
            to="/"
            className="text-blue-500 hover:text-blue-600 font-medium"
          >
            Back to Home
          </Link>
        </div>
      </div>
    );
  }

  return (
    <main
      className={`min-h-screen transition-colors duration-200 ${
        theme === 'dark' ? 'bg-gray-950' : 'bg-gray-50'
      }`}
    >
      {/* Header */}
      <div
        className={`transition-colors duration-200 ${
          theme === 'dark'
            ? 'bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900'
            : 'bg-gradient-to-br from-white via-gray-50 to-white'
        } border-b ${theme === 'dark' ? 'border-gray-800' : 'border-gray-200'} py-16 px-4`}
      >
        <div className="max-w-7xl mx-auto">
          {/* Back Button */}
          <button
            onClick={() => navigate(-1)}
            className={`flex items-center gap-2 mb-4 px-3 py-2 rounded-lg transition-colors ${
              theme === 'dark'
                ? 'bg-gray-800 hover:bg-gray-700 text-gray-300'
                : 'bg-gray-200 hover:bg-gray-300 text-gray-700'
            }`}
          >
            <ArrowLeft size={20} />
            Back
          </button>

          <div className="flex items-center gap-4 mb-4">
            <div className={`text-5xl`}>{categoryInfo.icon}</div>
            <div>
              <h1 className={`text-5xl md:text-6xl font-bold bg-gradient-to-r from-blue-500 via-purple-500 to-pink-500 bg-clip-text text-transparent`}>
                {categoryInfo.label}
              </h1>
            </div>
          </div>

          <p
            className={`text-lg ${
              theme === 'dark' ? 'text-gray-300' : 'text-gray-600'
            } max-w-2xl`}
          >
            {categoryInfo.description}
          </p>
        </div>
      </div>

      {/* Content */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Search Bar */}
        <div className="mb-8">
          <SearchBar
            value={searchQuery}
            onChange={setSearchQuery}
            placeholder={`Search in ${categoryInfo.label}...`}
          />
        </div>

        {/* Sort Options */}
        <div className="mb-8 flex flex-wrap gap-3">
          {(['latest', 'trending', 'popular'] as const).map((option) => (
            <button
              key={option}
              onClick={() => setSortBy(option)}
              className={`px-4 py-2 rounded-lg font-medium transition-all ${
                sortBy === option
                  ? 'bg-blue-500 text-white'
                  : theme === 'dark'
                  ? 'bg-gray-800 text-gray-300 hover:bg-gray-700'
                  : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
              }`}
            >
              {option === 'latest' ? 'Latest' : option === 'trending' ? 'Trending' : 'Popular'}
            </button>
          ))}
        </div>

        {/* Results Info */}
        <div className="mb-6">
          <p
            className={`text-sm font-medium ${
              theme === 'dark' ? 'text-gray-400' : 'text-gray-600'
            }`}
          >
            Showing <span className="font-bold text-blue-500">{filteredUpdates.length}</span> updates
            {searchQuery && ` matching "${searchQuery}"`}
          </p>
        </div>

        {/* Grid */}
        {filteredUpdates.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6 auto-rows-max">
            {filteredUpdates.map((update) => (
              <Card key={update.id} update={update} />
            ))}
          </div>
        ) : (
          <div
            className={`rounded-lg p-12 text-center ${
              theme === 'dark'
                ? 'bg-gray-800 border border-gray-700'
                : 'bg-white border border-gray-200'
            }`}
          >
            <p
              className={`text-lg font-medium ${
                theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
              } mb-2`}
            >
              No updates found
            </p>
            <p
              className={`${
                theme === 'dark' ? 'text-gray-400' : 'text-gray-500'
              }`}
            >
              Try a different search term or check back later.
            </p>
          </div>
        )}
      </div>
    </main>
  );
};
