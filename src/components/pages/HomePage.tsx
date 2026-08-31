import React, { useState, useMemo } from 'react';
import { useTheme } from '../../hooks/useTheme';
import { sampleUpdates, CATEGORY_INFO } from '../../data/sampleData';
import type { UpdateCategory, SortOption } from '../../types/updates';
import { Card } from '../common/Card';
import { SearchBar } from '../common/SearchBar';
import { FilterPanel } from '../common/FilterPanel';

export const HomePage: React.FC = () => {
  const { theme } = useTheme();
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategories, setSelectedCategories] = useState<UpdateCategory[]>([]);
  const [sortBy, setSortBy] = useState<SortOption>('latest');

  const filteredUpdates = useMemo(() => {
    let results = sampleUpdates;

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

    // Filter by categories
    if (selectedCategories.length > 0) {
      results = results.filter((update) =>
        selectedCategories.includes(update.category)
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
  }, [searchQuery, selectedCategories, sortBy]);

  const isFilterActive = selectedCategories.length > 0 || searchQuery !== '' || sortBy !== 'latest';

  const handleClearFilters = () => {
    setSearchQuery('');
    setSelectedCategories([]);
    setSortBy('latest');
  };

  return (
    <main
      className={`min-h-screen transition-colors duration-200 ${
        theme === 'dark' ? 'bg-gray-950' : 'bg-gray-50'
      }`}
    >
      {/* Hero Section */}
      <div
        className={`transition-colors duration-200 ${
          theme === 'dark'
            ? 'bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900'
            : 'bg-gradient-to-br from-white via-gray-50 to-white'
        } border-b ${theme === 'dark' ? 'border-gray-800' : 'border-gray-200'} py-16 px-4`}
      >
        <div className="max-w-7xl mx-auto">
          <h1
            className={`text-5xl md:text-6xl font-bold mb-4 bg-gradient-to-r from-blue-500 via-purple-500 to-pink-500 bg-clip-text text-transparent`}
          >
            Latest Updates
          </h1>
          <p
            className={`text-xl ${
              theme === 'dark' ? 'text-gray-300' : 'text-gray-600'
            } mb-8 max-w-2xl`}
          >
            Discover the most recent news and updates from Films, Technology, Science, Anime, and more.
          </p>
        </div>
      </div>

      {/* Main Content */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Search & Filters */}
        <div className="mb-12">
          <div className="mb-6">
            <SearchBar
              value={searchQuery}
              onChange={setSearchQuery}
              placeholder="Search updates by title, description, or tags..."
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
            {/* Filters Sidebar */}
            <div className="lg:col-span-1">
              <FilterPanel
                selectedCategories={selectedCategories}
                onCategoryChange={setSelectedCategories}
                sortBy={sortBy}
                onSortChange={setSortBy}
                onClear={handleClearFilters}
                isActive={isFilterActive}
              />
            </div>

            {/* Results */}
            <div className="lg:col-span-3">
              {/* Results Info */}
              <div className="mb-6 flex justify-between items-center flex-wrap gap-4">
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
                <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6 auto-rows-max">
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
                    Try adjusting your search or filters to find what you're looking for.
                  </p>
                  {isFilterActive && (
                    <button
                      onClick={handleClearFilters}
                      className="mt-4 px-4 py-2 bg-blue-500 hover:bg-blue-600 text-white rounded-lg font-medium transition-colors"
                    >
                      Clear Filters
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Category Preview Section */}
        {filteredUpdates.length > 0 && selectedCategories.length === 0 && (
          <div className="mt-20 pt-12 border-t border-gray-700/30">
            <h2
              className={`text-3xl font-bold mb-8 ${
                theme === 'dark' ? 'text-white' : 'text-gray-900'
              }`}
            >
              Browse by Category
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {Object.values(CATEGORY_INFO).map((cat) => {
                const count = sampleUpdates.filter((u) => u.category === cat.id).length;
                return (
                  <a
                    key={cat.id}
                    href={`/category/${cat.id}`}
                    className={`p-6 rounded-lg transition-all hover:shadow-lg hover:-translate-y-1 ${
                      theme === 'dark'
                        ? 'bg-gray-800 hover:bg-gray-750 border border-gray-700'
                        : 'bg-white hover:bg-gray-50 border border-gray-200'
                    }`}
                  >
                    <div className="flex items-start justify-between mb-3">
                      <h3 className={`text-xl font-bold ${
                        theme === 'dark' ? 'text-white' : 'text-gray-900'
                      }`}>
                        {cat.label}
                      </h3>
                      <span className={`px-3 py-1 rounded-full text-sm font-semibold ${cat.bgColor}`}>
                        {count} items
                      </span>
                    </div>
                    <p
                      className={`text-sm ${
                        theme === 'dark' ? 'text-gray-400' : 'text-gray-600'
                      }`}
                    >
                      {cat.description}
                    </p>
                  </a>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </main>
  );
};
