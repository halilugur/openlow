import React, { useMemo } from 'react';
import { useParams, Link, useNavigate } from 'react-router-dom';
import { ArrowLeft, Eye, Flame, CalendarDots, User, Newspaper } from '@phosphor-icons/react';
import { useTheme } from '../../hooks/useTheme';
import { sampleUpdates, CATEGORY_INFO } from '../../data/sampleData';
import { formatDate, formatViews } from '../../utils/formatters';
import { Card } from '../common/Card';

export const DetailPage: React.FC = () => {
  const { theme } = useTheme();
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const update = sampleUpdates.find((u) => u.id === id);

  const relatedUpdates = useMemo(() => {
    if (!update) return [];
    return sampleUpdates
      .filter((u) => u.category === update.category && u.id !== update.id)
      .slice(0, 3);
  }, [update]);

  if (!update) {
    return (
      <div
        className={`min-h-screen flex items-center justify-center ${
          theme === 'dark' ? 'bg-gray-950' : 'bg-gray-50'
        }`}
      >
        <div className="text-center">
          <h1
            className={`text-2xl font-bold mb-4 ${
              theme === 'dark' ? 'text-white' : 'text-gray-900'
            }`}
          >
            Update not found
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

  const categoryInfo = CATEGORY_INFO[update.category];

  return (
    <main
      className={`min-h-screen transition-colors duration-200 ${
        theme === 'dark' ? 'bg-gray-950' : 'bg-gray-50'
      }`}
    >
      {/* Header with Back Button */}
      <div
        className={`sticky top-16 z-30 transition-colors duration-200 ${
          theme === 'dark'
            ? 'bg-gray-900/95 border-gray-800'
            : 'bg-white/95 border-gray-200'
        } border-b backdrop-blur-md`}
      >
        <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <button
            onClick={() => navigate(-1)}
            className={`flex items-center gap-2 px-3 py-2 rounded-lg transition-colors font-medium ${
              theme === 'dark'
                ? 'bg-gray-800 hover:bg-gray-700 text-gray-300'
                : 'bg-gray-200 hover:bg-gray-300 text-gray-700'
            }`}
          >
            <ArrowLeft size={20} />
            Back
          </button>
        </div>
      </div>

      {/* Main Content */}
      <article className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        {/* Hero Image */}
        <div className="rounded-lg overflow-hidden mb-8 h-96 bg-gray-300">
          <img
            src={update.imageUrl}
            alt={update.title}
            className="w-full h-full object-cover"
            onError={(e) => {
              const img = e.target as HTMLImageElement;
              img.src = 'https://images.unsplash.com/photo-1633356122544-f134ef2944f1?w=800&h=600&fit=crop';
            }}
          />
        </div>

        {/* Article Header */}
        <div className="mb-8">
          {/* Category & Trending Badge */}
          <div className="flex flex-wrap gap-3 mb-4">
            <div
              className={`px-4 py-2 rounded-full text-sm font-semibold ${
                categoryInfo.bgColor
              } border ${categoryInfo.borderColor}`}
            >
              {update.category.charAt(0).toUpperCase() + update.category.slice(1)}
            </div>
            {update.trending && (
              <div className="px-4 py-2 rounded-full text-sm font-semibold bg-red-500/10 text-red-500 border border-red-500/30 flex items-center gap-2">
                <Flame size={16} weight="fill" />
                Trending
              </div>
            )}
          </div>

          {/* Title */}
          <h1
            className={`text-4xl md:text-5xl font-bold mb-6 leading-tight ${
              theme === 'dark' ? 'text-white' : 'text-gray-900'
            }`}
          >
            {update.title}
          </h1>

          {/* Metadata */}
          <div
            className={`flex flex-wrap items-center gap-6 mb-8 pb-8 border-b ${
              theme === 'dark' ? 'border-gray-800 text-gray-300' : 'border-gray-200 text-gray-600'
            }`}
          >
            <div className="flex items-center gap-2">
              <Newspaper size={18} />
              <span className="font-medium">{update.source}</span>
            </div>
            <div className="flex items-center gap-2">
              <User size={18} />
              <span className="font-medium">{update.author}</span>
            </div>
            <div className="flex items-center gap-2">
              <CalendarDots size={18} />
              <span className="font-medium">{formatDate(update.date)}</span>
            </div>
            <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-gray-700/50">
              <Eye size={18} />
              <span className="font-medium">{formatViews(update.views)} views</span>
            </div>
          </div>

          {/* Description */}
          <p
            className={`text-xl mb-8 leading-relaxed ${
              theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
            }`}
          >
            {update.description}
          </p>
        </div>

        {/* Full Content */}
        <div
          className={`prose prose-invert max-w-none mb-12 ${
            theme === 'dark' ? 'text-gray-300' : 'text-gray-700'
          }`}
        >
          <p className="text-lg leading-8">{update.fullContent}</p>
        </div>

        {/* Tags */}
        {update.tags.length > 0 && (
          <div className="mb-12 pb-12 border-b border-gray-700/30">
            <h3
              className={`text-lg font-semibold mb-4 ${
                theme === 'dark' ? 'text-white' : 'text-gray-900'
              }`}
            >
              Tags
            </h3>
            <div className="flex flex-wrap gap-3">
              {update.tags.map((tag) => (
                <Link
                  key={tag}
                  to={`/?search=${encodeURIComponent(tag)}`}
                  className={`px-4 py-2 rounded-full text-sm font-medium transition-colors ${
                    theme === 'dark'
                      ? 'bg-gray-800 text-gray-300 hover:bg-gray-700'
                      : 'bg-gray-200 text-gray-700 hover:bg-gray-300'
                  }`}
                >
                  #{tag}
                </Link>
              ))}
            </div>
          </div>
        )}

        {/* Related Articles */}
        {relatedUpdates.length > 0 && (
          <div>
            <h2
              className={`text-3xl font-bold mb-8 ${
                theme === 'dark' ? 'text-white' : 'text-gray-900'
              }`}
            >
              Related Updates
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {relatedUpdates.map((related) => (
                <Card key={related.id} update={related} />
              ))}
            </div>
          </div>
        )}
      </article>
    </main>
  );
};
