import os
import sys
from collections import Counter
import numpy as np
from keras.preprocessing.text import Tokenizer
from keras_preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense, Embedding, Conv1D, MaxPooling1D, GlobalAveragePooling1D
from keras.models import load_model

# 自动定位路径
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, '../data')
tmp_dir = os.path.join(current_dir, '../tmp')

base_dir = data_dir
train_dir = os.path.join(base_dir, 'cnews.train.txt')
test_dir = os.path.join(base_dir, 'cnews.test.txt')
val_dir = os.path.join(base_dir, 'cnews.val.txt')
vocab_dir = os.path.join(base_dir, 'cnews.vocab.txt')
save_dir = tmp_dir
save_path = os.path.join(save_dir, 'my_model.h5')
vocab_size = 5000


def open_file(filename, mode='r'):
    return open(filename, mode, encoding='utf-8', errors='ignore')


def read_file(filename):
    contents, labels = [], []
    with open_file(filename) as f:
        for line in f:
            try:
                label, content = line.strip().split('\t')
                if content:
                    contents.append(content)
                    labels.append(label)
            except:
                pass
    return contents, labels


def build_vocab(train_dir, vocab_dir, vocab_size=5000):
    train_contents, train_labels = read_file(train_dir)
    all_data = []
    for content in train_contents:
        all_data.extend(content)
    counter = Counter(all_data)
    count_pairs = counter.most_common(vocab_size - 1)
    words, _ = list(zip(*count_pairs))
    words = ['<PAD>'] + list(words)
    open_file(vocab_dir, mode='w').write('\n'.join(words) + '\n')


def read_vocab(vocab_dir):
    with open_file(vocab_dir) as fp:
        words = [_.strip() for _ in fp.readlines()]
    word_to_id = dict(zip(words, range(len(words))))
    return words, word_to_id


def read_category():
    categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
    cat_to_id = dict(zip(categories, range(len(categories))))
    return categories, cat_to_id


def to_words(content, words):
    return ''.join(words[x] for x in content)


def process_file(filename, word_to_id, cat_to_id, max_length=600):
    contents, labels = read_file(filename)
    data_id, label_id = [], []
    for i in range(len(contents)):
        data_id.append([word_to_id[x] for x in contents[i] if x in word_to_id])
        label_id.append(cat_to_id[labels[i]])
    x_pad = pad_sequences(data_id, max_length)
    y_pad = np.eye(len(cat_to_id))[label_id]
    return x_pad, y_pad


def build_model(input_shape, num_classes):
    model = Sequential()
    model.add(Embedding(vocab_size, 128, input_length=input_shape[1]))
    model.add(Conv1D(128, 5, activation='relu'))
    model.add(MaxPooling1D(5))
    model.add(Conv1D(128, 5, activation='relu'))
    model.add(MaxPooling1D(5))
    model.add(Conv1D(128, 5, activation='relu'))
    model.add(GlobalAveragePooling1D())
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    if not os.path.exists(vocab_dir):
        build_vocab(train_dir, vocab_dir, vocab_size)
    words, word_to_id = read_vocab(vocab_dir)
    categories, cat_to_id = read_category()
    x_train, y_train = process_file(train_dir, word_to_id, cat_to_id)
    x_val, y_val = process_file(val_dir, word_to_id, cat_to_id)
    model = build_model(x_train.shape, len(categories))
    model.fit(x_train, y_train, batch_size=64, epochs=10, validation_data=(x_val, y_val))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    model.save(save_path)
    model1 = load_model(save_path)
    x_test, y_test = process_file(test_dir, word_to_id, cat_to_id)
    loss, accuracy = model1.evaluate(x_test, y_test)
    print('test loss:', loss)
    print('test accuracy:', accuracy)