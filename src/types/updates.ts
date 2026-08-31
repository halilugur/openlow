export type UpdateCategory = 'films' | 'news' | 'technology' | 'inventions' | 'anime' | 'more';

export interface Update {
  id: string;
  title: string;
  description: string;
  fullContent: string;
  category: UpdateCategory;
  imageUrl: string;
  date: Date;
  source: string;
  author: string;
  tags: string[];
  views: number;
  trending: boolean;
}

export interface CategoryInfo {
  id: UpdateCategory;
  label: string;
  description: string;
  icon: string;
  color: string;
  bgColor: string;
  borderColor: string;
}

export type SortOption = 'latest' | 'trending' | 'popular';

export interface FilterState {
  categories: UpdateCategory[];
  searchQuery: string;
  sortBy: SortOption;
}
