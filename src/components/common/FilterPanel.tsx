import React from 'react';
import { X } from '@phosphor-icons/react';
import type { UpdateCategory, SortOption } from '../../types/updates';
import { useTheme } from '../../hooks/useTheme';
import { CATEGORY_INFO } from '../../data/sampleData';

interface FilterPanelProps {
  selectedCategories: UpdateCategory[];
  onCategoryChange: (categories: UpdateCategory[]) => void;
  sortBy: SortOption;
  onSortChange: (sort: SortOption) => void;
  onClear: () => void;
  isActive: boolean;
}

export const FilterPanel: React.FC<FilterPanelProps> = ({
  selectedCategories,
  onCategoryChange,
  sortBy,
  onSortChange,
  onClear,
  isActive,
}) => {
  const { theme } = useTheme();
  const categories: UpdateCategory[] = ['films', 'news', 'technology', 'inventions', 'anime', 'more'];

  const toggleCategory = (cat: UpdateCategory) => {
    if (selectedCategories.includes(cat)) {
      onCategoryChange(selectedCategories.filter((c) => c !== cat));
    } else {
      onCategoryChange([...selectedCategories, cat]);
    }
  };

  return (
    <div
      className={`rounded-lg p-4 transition-colors ${
        theme === 'dark'
          ? 'bg-gray-800 border border-gray-700'
          : 'bg-white border border-gray-200'
      }`}
    >
      {/* Header */}
      <div className="flex justify-between items-center mb-4">
        <h3 className={`font-semibold text-lg ${theme === 'dark' ? 'text-white' : 'text-gray-900'}`}>
          Filters & Sort
        </h3>
        {isActive && (
          <button
            onClick={onClear}
            className="text-sm text-blue-500 hover:text-blue-600 font-medium flex items-center gap-1"
          >
            <X size={16} />
            Clear All
          </button>
        )}
      </div>

      {/* Sort Options */}
      <div className="mb-6">
        <label className={`block text-sm font-medium mb-3 ${
          theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
        }`}>
          Sort By
        </label>
        <div className="space-y-2">
          {(['latest', 'trending', 'popular'] as const).map((option) => (
            <label key={option} className="flex items-center gap-3 cursor-pointer">
              <input
                type="radio"
                name="sort"
                value={option}
                checked={sortBy === option}
                onChange={() => onSortChange(option)}
                className="w-4 h-4 accent-blue-500"
              />
              <span className={`text-sm capitalize ${
                theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
              }`}>
                {option === 'latest' ? 'Latest Updates' : option === 'trending' ? 'Trending Now' : 'Most Popular'}
              </span>
            </label>
          ))}
        </div>
      </div>

      {/* Category Filters */}
      <div className={`border-t ${theme === 'dark' ? 'border-gray-700' : 'border-gray-200'} pt-6`}>
        <label className={`block text-sm font-medium mb-3 ${
          theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
        }`}>
          Categories
        </label>
        <div className="space-y-2">
          {categories.map((cat) => (
            <label key={cat} className="flex items-center gap-3 cursor-pointer">
              <input
                type="checkbox"
                checked={selectedCategories.includes(cat)}
                onChange={() => toggleCategory(cat)}
                className="w-4 h-4 accent-blue-500 rounded"
              />
              <span className={`text-sm ${
                theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
              }`}>
                {CATEGORY_INFO[cat].label}
              </span>
            </label>
          ))}
        </div>
      </div>
    </div>
  );
};
