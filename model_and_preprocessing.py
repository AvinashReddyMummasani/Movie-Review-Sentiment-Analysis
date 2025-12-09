
import pandas as pd
import numpy as np

df=pd.read_csv('IMDB Dataset.csv')
df.head()


df['review']=df['review'].str.lower()

import string
punc=string.punctuation

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('punkt')
from nltk.tokenize import word_tokenize

stop_words=stopwords.words('english')
import re
html_pattern = re.compile('<.*?>')

remove_words=list(punc)+stop_words

def remove_unn(s):
  for i in punc:
    s=s.replace(i,'')
  s=html_pattern.sub(r'',s)
  s=s.split(' ')
  s=[i for i in s if i not in stop_words]
  return ' '.join(s)

df['review']=df['review'].apply(remove_unn)


df['review'].apply(lambda x:len(x.split(' '))).sum()

from nltk.stem import PorterStemmer
ps=PorterStemmer()
def steming(s):
    l=[]
    for i in s.split():
        l.append(ps.stem(i))

    return ' '.join(l)

df['review']=df['review'].apply(steming)

corpus=[]
for i in range(df.shape[0]):
  corpus.append(df['review'][i])

corpus=' '.join(corpus)


from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=300)
cv.fit([corpus])

cv.vocabulary_


cv_bi=CountVectorizer(max_features=300,ngram_range=(2,2))
cv_bi.fit([corpus])
cv_bi.vocabulary_

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf=TfidfVectorizer(max_features=300)
tfidf.fit([corpus])
tfidf.get_feature_names_out()

review=[]
for i in range(df.shape[0]):
  review.append(tfidf.transform([df['review'][i]]).toarray()[0])

import numpy as np

review=np.array(review)

X=review

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
y=le.fit_transform(df['sentiment'])

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

from sklearn.metrics import accuracy_score

from sklearn.naive_bayes import MultinomialNB

mn=MultinomialNB()
mn.fit(X_train,y_train)
y_pred=mn.predict(X_test)
print(accuracy_score(y_test,y_pred))

def text_to_vec(t):
  t=t.lower()
  t=remove_unn(t)
  t=steming(t)
  return np.array(tfidf.transform([t]).toarray()[0])

import pickle
with open("model.pkl", "wb") as f:
    pickle.dump(mn, f)
