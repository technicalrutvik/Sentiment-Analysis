#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install wordcloud')
get_ipython().system('pip install textblob')


# In[2]:


import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px


from wordcloud import WordCloud
import nltk
import re
import string
from nltk.corpus import stopwords
nltk.download('punkt')
nltk.download('stopwords')
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
plt.style.use('fivethirtyeight')

stop_words = stopwords.words()


# In[3]:


from bs4 import BeautifulSoup
from nltk.tokenize.toktok import ToktokTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,precision_score,recall_score,f1_score


# In[4]:


STOPWORDS = stopwords.words("english")
tokenizer=ToktokTokenizer()


# In[5]:


df=pd.read_csv('C:\\Users\\rutvi\\Downloads\\TweetIDs_.csv',encoding='ISO-8859-1')
df.head()


# In[6]:


pol=[] 
for i in df.text.values:
    try:
        analysis =TextBlob(i)
        pol.append(analysis.sentiment.polarity)
        
    except:
        pol.append(0)


# In[7]:


df['pol']=pol

df['pol'][df.pol==0]= 0

df['pol'][df.pol > 0]= 1
df['pol'][df.pol < 0]= -1


# In[8]:


LEMMATIZER = WordNetLemmatizer()
def simple_lemma(text):
    text = text.lower()
    text = text.strip()  # Remove extra spaces
    text = text.replace("#", "")  # Remove hashtags
    text = text.replace("", "")  # Remove hashtags
    text = re.sub(r"http\S+", "", text)  # Removed urls
    text = re.sub(r"[^\w\s]", "", text)  # Removed punctuations #Sentence
    text = text.split()
    text = [word for word in text if word not in STOPWORDS]  # Removing stopwords
    text = [LEMMATIZER.lemmatize(word) for word in text]  # Lemmatize words
    return " ".join(text)


# In[9]:


df['text']=df.text.apply(simple_lemma)


# In[10]:


def remove_html(text):
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

#Removing the square brackets
def remove_square_bracket(text):
    return re.sub('\[[^]]*\]', '', text)

#Removing the noisy text
def operation_text(text):
    text = remove_html(text)
    text = remove_square_bracket(text)
    return text
#Apply function on review column
df['text']=df['text'].apply(operation_text)


# In[11]:


def remove_charcter(text, remove_digits=True):
    pattern=r'[^a-zA-z0-9\s]'
    text=re.sub(pattern,'',text)
    return text
#Apply function on review column
df['text']=df['text'].apply(remove_charcter)


# In[12]:


def stem_(text):
    ps=nltk.porter.PorterStemmer()
    text= ' '.join([ps.stem(word) for word in text.split()])
    return text
#Apply function on review column
df['text']=df['text'].apply(stem_)


# In[13]:


def remove_html(text):
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

#Removing the square brackets
def remove_square_bracket(text):
    return re.sub('\[[^]]*\]', '', text)

#Removing the noisy text
def operation_text(text):
    text = remove_html(text)
    text = remove_square_bracket(text)
    return text
#Apply function on review column
df['text']=df['text'].apply(operation_text)


# In[14]:


df


# In[15]:


text = " ".join(i for i in df['text'])
wordcloud = WordCloud( background_color="black").generate(text)

plt.figure( figsize=(15,10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('wordcloud for text')
plt.show()


# In[16]:


text = " ".join(i for i in df[df['pol']== 1.0]['text'])
#stopwords = set(STOPWORDS)
wordcloud = WordCloud( background_color="white").generate(text)
#wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
plt.figure( figsize=(15,10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('wordcloud for positive review')
plt.show()


# In[17]:


text = " ".join(i for i in df[df['pol']== 0.0]['text'])
#stopwords = set(STOPWORDS)
wordcloud = WordCloud( background_color="white").generate(text)
#wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
plt.figure( figsize=(15,10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('wordcloud for neutral review')
plt.show()


# In[18]:


text = " ".join(i for i in df[df['pol']== -1.0]['text'])
#stopwords = set(STOPWORDS)
wordcloud = WordCloud( background_color="white").generate(text)
#wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
plt.figure( figsize=(15,10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.title('wordcloud for negative review')
plt.show()


# In[19]:


dt = df
dt_=df

import pandas as pd
import matplotlib.pyplot as plt

# Create a pandas Series with the count of each sentiment score
sentiment_counts = df['pol'].value_counts()

# Create a list of labels for the pie chart
labels = ['Positive', 'Neutral', 'Negative']

# Create a pie chart using the matplotlib library
plt.pie(sentiment_counts, labels=labels, autopct='%1.1f%%', startangle=90)

# Add a title to the pie chart
plt.title('Distribution of Sentiment Scores')

# Display the pie chart
plt.show()
sentiment_counts


# In[20]:


import pandas as pd
import matplotlib.pyplot as plt

dt = df['pol']
sentiment_labels = ['Neutral', 'Positive', 'Negative']
sentiment_counts = dt.value_counts()

plt.barh(sentiment_labels, sentiment_counts, color=['grey', 'green', 'red'], alpha=0.7)
plt.title('Sentiment Distribution')
plt.xlabel('Number of Comments')
plt.show()


# In[21]:


dt_['no_sw'] = dt_['text'].apply(lambda x: ' '.join([word for word in x.split() if word not in (stop_words)]))


# In[22]:


import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

dt = df['no_sw']
cnt = Counter()
for text in dt.values:
    for word in text.split():
        cnt[word] += 1

top_words = cnt.most_common(10)
top_words_df = pd.DataFrame(top_words, columns=['word', 'count'])

plt.bar(top_words_df['word'], top_words_df['count'], color='blue', alpha=0.7)
plt.title('Top 10 Most Common Words')
plt.xlabel('Words')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()


# In[23]:


#print negative tweets

sortedDF = df.sort_values(by=['pol'])
for i in range(0,sortedDF.shape[0]):
    if(sortedDF['pol'][i]==-1.0):
        print(sortedDF['text'][i])


# In[24]:


#print positive tweets
sortedDF = df.sort_values(by=['pol'],ascending=1)
for i in range(0,sortedDF.shape[0]):
    if(sortedDF['pol'][i]==-1.0):
        print(sortedDF['text'][i])


# In[25]:


stop=set(stopwords.words('english'))
# print(stop)

#removing the stopwords
def remove_stopwords(text, is_lower_case=False):
    tokens = tokenizer.tokenize(text)
    tokens = [token.strip() for token in tokens]
    if is_lower_case:
        filtered_tokens = [token for token in tokens if token not in stopword_list]
    else:
        filtered_tokens = [token for token in tokens if token.lower() not in STOPWORDS]
    filtered_text = ' '.join(filtered_tokens)    
    return filtered_text
#Apply function on review column
df['text']=df['text'].apply(remove_stopwords)


# In[26]:


df['text']=df.text.apply(simple_lemma)


# In[27]:


df['text']


# In[28]:


X = df['text']
y = df['pol']


# In[29]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


# In[30]:


vect = CountVectorizer()
X_train_count_vectorizer=vect.fit_transform(X_train)
X_test_count_vectorizer=vect.transform(X_test)
print(X_train_count_vectorizer.shape, X_test_count_vectorizer.shape)


# In[31]:


tf =TfidfVectorizer()
X_train_tfidf_vectorizer=tf.fit_transform(X_train)
X_test_tfidf_vectorizer=tf.transform(X_test)
print(X_train_tfidf_vectorizer.shape, X_test_tfidf_vectorizer.shape)


# In[32]:


lr=LogisticRegression(penalty='l2',max_iter=500,C=1,random_state=42)
#Fitting the model for Bag of words
lr_bow=lr.fit(X_train_count_vectorizer,y_train)
print(lr_bow)
#Fitting the model for tfidf features
lr_tfidf=lr.fit(X_train_tfidf_vectorizer,y_train)
print(lr_tfidf)


# In[33]:


#Predicting the model for bag of words
lr_bow_predict=lr.predict(X_test_count_vectorizer)
print(lr_bow_predict)
##Predicting the model for tfidf features
lr_tfidf_predict=lr.predict(X_test_tfidf_vectorizer)
print(lr_tfidf_predict)


# In[34]:


#Accuracy score for bag of words
lr_bow_score=accuracy_score(y_test,lr_bow_predict)
print("lr_bow_score :",lr_bow_score)
#Accuracy score for tfidf features
lr_tfidf_score=accuracy_score(y_test,lr_tfidf_predict)
print("lr_tfidf_score :",lr_tfidf_score)


# In[35]:




# Create Decision Tree classifer object
clf = DecisionTreeClassifier()

clf_bow=clf.fit(X_train_count_vectorizer,y_train)
print(clf_bow)

clf_tfidf=clf.fit(X_train_tfidf_vectorizer,y_train)
print(clf_tfidf)

clf_bow_predict=clf.predict(X_test_count_vectorizer)
print(clf_bow_predict)
##Predicting the model for tfidf features
clf_tfidf_predict=clf.predict(X_test_tfidf_vectorizer)
print(clf_tfidf_predict)


# In[40]:


#Accuracy score for bag of words
clf_bow_score=accuracy_score(y_test,lr_bow_predict)
print("clf_bow_score :",clf_bow_score)
#Accuracy score for tfidf features
clf_tfidf_score=accuracy_score(y_test,clf_tfidf_predict)
print("clf_tfidf_score :",clf_tfidf_score)


# In[37]:


from sklearn.naive_bayes import MultinomialNB
MNBclf = MultinomialNB()
#Fitting the model for Bag of words
MNBclf_bow=MNBclf.fit(X_train_count_vectorizer,y_train)
print(MNBclf_bow)
#Fitting the model for tfidf features
MNBclf_tfidf=MNBclf.fit(X_train_tfidf_vectorizer,y_train)
print(MNBclf_tfidf)


# In[38]:


#Predicting the model for bag of words
MNBclf_bow_predict=MNBclf.predict(X_test_count_vectorizer)
print(MNBclf_bow_predict)
##Predicting the model for tfidf features
MNBclf_tfidf_predict=MNBclf.predict(X_test_tfidf_vectorizer)
print(MNBclf_tfidf_predict)


# In[41]:


#Accuracy score for bag of words
MNBclf_bow_score=accuracy_score(y_test,MNBclf_bow_predict)
print("MNBclf_bow_score :",MNBclf_bow_score)
#Accuracy score for tfidf features
MNBclf_tfidf_score=accuracy_score(y_test,MNBclf_tfidf_predict)
print("MNBclf_tfidf_score :",MNBclf_tfidf_score)

