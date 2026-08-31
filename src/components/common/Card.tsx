import React from 'react';
import { Link } from 'react-router-dom';
import { Eye, Flame } from '@phosphor-icons/react';
import type { Update } from '../../types/updates';
import { useTheme } from '../../hooks/useTheme';
import { formatDate, formatViews, truncateText } from '../../utils/formatters';
import { CATEGORY_INFO } from '../../data/sampleData';

interface CardProps {
  update: Update;
}

export const Card: React.FC<CardProps> = ({ update }) => {
  const { theme } = useTheme();
  const categoryInfo = CATEGORY_INFO[update.category];

  return (
    <Link to={`/update/${update.id}`}>
      <div
        className={`rounded-lg overflow-hidden transition-all duration-300 hover:shadow-xl hover:-translate-y-1 cursor-pointer h-full ${
          theme === 'dark'
            ? 'bg-gray-800 hover:bg-gray-750 border border-gray-700'
            : 'bg-white hover:bg-gray-50 border border-gray-200'
        }`}
      >
        {/* Image */}
        <div className="relative h-48 bg-gray-300 overflow-hidden">
          <img
            src={update.imageUrl}
            alt={update.title}
            className="w-full h-full object-cover hover:scale-105 transition-transform duration-300"
            onError={(e) => {
              const img = e.target as HTMLImageElement;
              img.src = 'https://images.unsplash.com/photo-1633356122544-f134ef2944f1?w=500&h=300&fit=crop';
            }}
          />
          {/* Category Badge */}
          <div
            className={`absolute top-3 right-3 px-3 py-1 rounded-full text-xs font-semibold flex items-center gap-1 ${categoryInfo.bgColor} border ${categoryInfo.borderColor} ${
              theme === 'dark' ? 'text-gray-100' : 'text-gray-900'
            }`}
          >
            {update.category.charAt(0).toUpperCase() + update.category.slice(1)}
          </div>

          {/* Trending Badge */}
          {update.trending && (
            <div className="absolute top-3 left-3 px-3 py-1 rounded-full text-xs font-semibold bg-red-500/90 text-white flex items-center gap-1">
              <Flame size={14} weight="fill" />
              Trending
            </div>
          )}
        </div>

        {/* Content */}
        <div className="p-4 flex flex-col h-full">
          <h3
            className={`font-bold text-lg mb-2 line-clamp-2 ${
              theme === 'dark' ? 'text-white' : 'text-gray-900'
            }`}
          >
            {update.title}
          </h3>

          <p
            className={`text-sm mb-4 line-clamp-2 flex-grow ${
              theme === 'dark' ? 'text-gray-400' : 'text-gray-600'
            }`}
          >
            {truncateText(update.description, 120)}
          </p>

          {/* Footer */}
          <div className="flex items-center justify-between pt-3 border-t border-gray-700/50">
            <div className="text-xs">
              <p className={`font-medium ${theme === 'dark' ? 'text-gray-300' : 'text-gray-700'}`}>
                {update.source}
              </p>
              <p className={`text-xs ${theme === 'dark' ? 'text-gray-500' : 'text-gray-500'}`}>
                {formatDate(update.date)}
              </p>
            </div>

            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1 px-2 py-1 rounded-full bg-gray-700/50">
                <Eye size={14} />
                <span className="text-xs font-medium">{formatViews(update.views)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </Link>
  );
};
