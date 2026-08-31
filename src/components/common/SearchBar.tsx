import React from 'react';
import { MagnifyingGlass, X } from '@phosphor-icons/react';
import { useTheme } from '../../hooks/useTheme';

interface SearchBarProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}

export const SearchBar: React.FC<SearchBarProps> = ({
  value,
  onChange,
  placeholder = 'Search updates...',
}) => {
  const { theme } = useTheme();

  return (
    <div
      className={`relative flex items-center rounded-lg border transition-colors ${
        theme === 'dark'
          ? 'bg-gray-800 border-gray-700'
          : 'bg-white border-gray-300'
      } focus-within:ring-2 focus-within:ring-blue-500`}
    >
      <MagnifyingGlass
        size={20}
        weight="bold"
        className={`ml-3 ${theme === 'dark' ? 'text-gray-500' : 'text-gray-400'}`}
      />
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className={`flex-1 px-4 py-3 rounded-lg border-0 outline-none transition-colors ${
          theme === 'dark'
            ? 'bg-gray-800 text-white placeholder-gray-500'
            : 'bg-white text-gray-900 placeholder-gray-400'
        }`}
      />
      {value && (
        <button
          onClick={() => onChange('')}
          className={`mr-3 p-1 hover:bg-gray-700/30 rounded transition-colors ${
            theme === 'dark' ? 'text-gray-400' : 'text-gray-500'
          }`}
          aria-label="Clear search"
        >
          <X size={20} />
        </button>
      )}
    </div>
  );
};
