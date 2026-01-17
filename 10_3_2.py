import os
import pandas as pd
import jieba
from sklearn.model_selection import train_test_split
from keras.preprocessing.text import Tokenizer
from keras_preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM

# 自动定位路径
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, '../data')

# 读取数据
neg = pd.read_excel(os.path.join(data_dir, 'neg.xls'), header=None, index_col=None)
pos = pd.read_excel(os.path.join(data_dir, 'pos.xls'), header=None, index_col=None)
comment = pd.read_excel(os.path.join(data_dir, 'sum.xls'), header=None, index_col=None)

# 数据预处理
neg['label'] = 0
pos['label'] = 1
all_data = pd.concat([neg, pos], ignore_index=True)
all_data['cut_comment'] = all_data[0].apply(lambda x: ' '.join(jieba.lcut(str(x))))

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(all_data['cut_comment'], all_data['label'], test_size=0.2)

# 文本向量化
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)
X_train_pad = pad_sequences(X_train_seq, maxlen=100)
X_test_pad = pad_sequences(X_test_seq, maxlen=100)

# 构建模型
model = Sequential()
model.add(Embedding(5000, 128, input_length=100))
model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 训练模型
model.fit(X_train_pad, y_train, batch_size=32, epochs=5, validation_data=(X_test_pad, y_test))

# 预测示例
def predict_sentiment(text):
    cut_text = ' '.join(jieba.lcut(text))
    seq = tokenizer.texts_to_sequences([cut_text])
    pad_seq = pad_sequences(seq, maxlen=100)
    pred = model.predict(pad_seq)
    return '正面' if pred[0][0] > 0.5 else '负面'

# 测试预测
test_comment = comment[0].iloc[0]
print(f'测试评论：{test_comment}')
print(f'情感预测：{predict_sentiment(test_comment)}')