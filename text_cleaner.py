import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

class TextCleaner:
    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        # Assumes you've already done the nltk.download() calls elsewhere
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize raw text."""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Keep alphanumerics and basic punctuation
        text = re.sub(r'[^a-z0-9\s.,!?]', '', text)
        
        return text
    
    def tokenize(self, text: str):
        """Tokenize text into word tokens."""
        if not text:
            return []
        return word_tokenize(text)
    
    def remove_stop_words(self, tokens):
        """Remove stopwords from tokens."""
        return [word for word in tokens if word not in self.stop_words]
    
    def lemmatize_tokens(self, tokens):
        """Lemmatize tokens."""
        return [self.lemmatizer.lemmatize(word) for word in tokens]
    
    def process(self, text: str) -> str:
        """Full preprocessing pipeline: clean → tokenize → (stopwords) → (lemmatize)."""
        # Clean
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = self.remove_stop_words(tokens)
        
        # Lemmatize
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        return ' '.join(tokens)

