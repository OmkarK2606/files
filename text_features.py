from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import re

class TextFeatureExtractor:
    def __init__(self):
        self.tfidf_vectorizer = None
    
    def extract_tfidf_features(self, texts, max_features=5000, ngram_range=(1, 2)):
        """Extract TF-IDF features"""
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                min_df=2,
                max_df=0.95
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf_vectorizer.transform(texts)
        
        return tfidf_matrix
    
    def extract_statistical_features(self, texts):
        """Extract statistical features from text"""
        features = []
        
        for text in texts:
            if not isinstance(text, str):
                text = ""
            
            # Basic statistics
            char_count = len(text)
            word_list = text.split()
            word_count = len(word_list)

            # Sentence count (ignore empty splits)
            sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
            sentence_count = len(sentences)
            
            # Average lengths
            avg_word_length = char_count / word_count if word_count > 0 else 0
            avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
            
            # Punctuation features
            exclamation_count = text.count('!')
            question_count = text.count('?')
            uppercase_count = sum(1 for c in text if c.isupper())
            
            # Lexical diversity
            unique_words = len(set(word_list))
            lexical_diversity = unique_words / word_count if word_count > 0 else 0
            
            features.append([
                char_count,
                word_count,
                sentence_count,
                avg_word_length,
                avg_sentence_length,
                exclamation_count,
                question_count,
                uppercase_count,
                lexical_diversity
            ])
        
        return np.array(features)
    
    def extract_readability_features(self, texts):
        """Extract readability scores"""
        from textstat import flesch_reading_ease, flesch_kincaid_grade
        
        features = []
        for text in texts:
            if not isinstance(text, str) or len(text.strip()) == 0:
                features.append([0, 0])
                continue
            
            try:
                flesch_ease = flesch_reading_ease(text)
                flesch_grade = flesch_kincaid_grade(text)
            except Exception:
                flesch_ease = 0
                flesch_grade = 0
            
            features.append([flesch_ease, flesch_grade])
        
        return np.array(features)

