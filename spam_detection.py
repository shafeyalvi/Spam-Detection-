import pandas as pd, re, nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')

# 1. Load data
df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']]
df.columns = ['label', 'text']

# 2. Preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-z\s]', '', text.lower())   # lowercase + punctuation remove
    words = text.split()                            # tokenization
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['clean'] = df['text'].apply(clean_text)


# 3. TF-IDF + split
X = TfidfVectorizer().fit_transform(df['clean'])
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train
model = MultinomialNB().fit(X_train, y_train)

# 5. Results
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred))

# Custom test: live demo ke liye
vec = TfidfVectorizer().fit(df['clean'])
model = MultinomialNB().fit(vec.transform(df['clean']), y)

def check(msg):
    return model.predict(vec.transform([clean_text(msg)]))[0]

print(check("Congratulations! You won a free iPhone, click now"))
print(check("Bro kal class ke baad milte hain"))
print(check("URGENT! Claim your prize of $1000 now, call 0800123456"))
