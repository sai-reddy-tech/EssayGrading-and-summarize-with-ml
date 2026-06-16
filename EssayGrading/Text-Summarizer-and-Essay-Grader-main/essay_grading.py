from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
import pandas as pd
stop_words=set(stopwords.words('english'))
import numpy as np
import nltk
from sklearn.feature_extraction.text import CountVectorizer
import pickle
import os

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
count_fit=pd.read_csv(os.path.join(SCRIPT_DIR, 'count_fit_data.csv'))

def grade(essay):
    
    
    essay=re.sub("[^A-Za-z ]","",essay)
    x=[]
    for i in essay.split():
        
        if i.startswith("@") and i in stop_words:
            continue
        else:
            x.append(i)        
    essay=' '.join(x).lower()
    essay_df=pd.DataFrame({'essay':[essay]})
    #return essay_df


    def sent2word(x):
        x=re.sub("[^A-Za-z0-9]"," ",x)
        words=nltk.word_tokenize(x)
        return words

    def essay2word(essay):
        essay = essay.strip()
        tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')
        raw = tokenizer.tokenize(essay)
        final_words=[]
        for i in raw:
            if(len(i)>0):
                final_words.append(sent2word(i))
        return final_words

    def noOfWords(essay):
        count=0
        for i in essay2word(essay):
            count=count+len(i)
        return count

    def noOfChar(essay):
        count=0
        for i in essay2word(essay):
            for j in i:
                count=count+len(j)
        return count

    def avg_word_len(essay):
        return noOfChar(essay)/noOfWords(essay)

    def noOfSent(essay):
        return len(essay2word(essay))

    def count_pos(essay):
        sentences = essay2word(essay)
        noun_count=0
        adj_count=0
        verb_count=0
        adverb_count=0
        for i in sentences:
            pos_sentence = nltk.pos_tag(i)
            for j in pos_sentence:
                pos_tag = j[1]
                if(pos_tag[0]=='N'):
                    noun_count+=1
                elif(pos_tag[0]=='V'):
                    verb_count+=1
                elif(pos_tag[0]=='J'):
                    adj_count+=1
                elif(pos_tag[0]=='R'):
                    adverb_count+=1
        return noun_count,verb_count,adj_count,adverb_count

    pro_test = essay_df.copy()
    pro_test['char_count'] = pro_test['essay'].apply(noOfChar)
    pro_test['word_count'] = pro_test['essay'].apply(noOfWords)
    pro_test['sent_count'] = pro_test['essay'].apply(noOfSent)
    pro_test['avg_word_len'] = pro_test['essay'].apply(avg_word_len)

    pro_test['noun_count'], pro_test['adj_count'], pro_test['verb_count'], pro_test['adv_count'] = zip(*pro_test['essay'].map(count_pos))
    #pro_data.to_csv("Processed_data.csv")

    vectorizer = CountVectorizer(max_features = 10000, ngram_range=(1, 3), stop_words='english')
    count_vectorfit = vectorizer.fit(count_fit['clean_essay'])
    count_transform=vectorizer.transform(pro_test['essay'])
    # feature_names = vectorizer.get_feature_names()  # deprecated in newer scikit-learn; not used below
    x = count_transform.toarray()
    X_test = np.concatenate((pro_test.iloc[:, 2:], pd.DataFrame(x)), axis = 1)

    try:
        model=pickle.load(open(os.path.join(SCRIPT_DIR, "svr_pp"),'rb'))
        ypred=model.predict(X_test)
        return ypred[0]
    except FileNotFoundError:
        # Fallback: basic rule-based grading when model is missing
        word_count = pro_test['word_count'].iloc[0]
        sent_count = pro_test['sent_count'].iloc[0]
        avg_word_len = pro_test['avg_word_len'].iloc[0]
        
        # Simple scoring based on essay metrics (0-10 scale)
        score = 5.0  # base score
        
        # Word count scoring (optimal: 200-500 words)
        if 200 <= word_count <= 500:
            score += 2.0
        elif 100 <= word_count < 200 or 500 < word_count <= 700:
            score += 1.0
        elif word_count < 100:
            score -= 1.0
            
        # Sentence count (optimal: 8-20 sentences)
        if 8 <= sent_count <= 20:
            score += 1.0
        elif sent_count < 5:
            score -= 0.5
            
        # Average word length (optimal: 4-6 characters)
        if 4.0 <= avg_word_len <= 6.0:
            score += 1.0
        elif avg_word_len < 3.0:
            score -= 0.5
            
        # Vocabulary diversity
        noun_count = pro_test['noun_count'].iloc[0]
        verb_count = pro_test['verb_count'].iloc[0]
        adj_count = pro_test['adj_count'].iloc[0]
        
        if noun_count > 10 and verb_count > 5:
            score += 1.0
        if adj_count > 5:
            score += 0.5
            
        # Cap score between 1-10
        score = max(1.0, min(10.0, score))
        return round(score, 1)
