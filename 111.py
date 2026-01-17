import os
import http.client
import json
import ssl
from jieba import lcut, add_word
import tensorflow as tf
from Seq2Seq import Encoder, Decoder  # 导入你的原始Seq2Seq类
from flask import Flask, render_template, request, jsonify

# ========== 豆包API配置（基于http.client） ==========
DOUBAO_API_KEY = "dc2bd008-7c45-4744-ba12-ec6754d8c1a1"  # 替换为你的API Key
DOUBAO_MODEL_ID = "doubao-seed-1-6-lite-251015"
DOUBAO_HOST = "ark.cn-beijing.volces.com"
DOUBAO_PATH = "/api/v3/chat/completions"

# ========== 修复路径（绝对路径，兼容Windows） ==========
# 获取app.py所在目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 项目根目录（AI_QuestionAnswering）
root_dir = os.path.dirname(current_dir)
# 替换相对路径为绝对路径
data_path = os.path.join(root_dir, "data", "ids")
checkpoint_path = os.path.join(root_dir, "tmp", "model")

# 原参数保持不变
embedding_dim = 256
hidden_dim = 512
MAX_LENGTH = 50
CONST = {'_BOS': 0, '_EOS': 1, '_PAD': 2, '_UNK': 3}

# ========== 新增：基于http.client的豆包API调用函数 ==========
def call_doubao_api(prompt):
    """使用Python内置http.client调用豆包聊天API"""
    if not prompt:
        return "请输入聊天内容～"
    
    # 构建请求体
    payload = json.dumps({
        "model": DOUBAO_MODEL_ID,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    })

    # 构建请求头
    headers = {
        'Authorization': f'Bearer {DOUBAO_API_KEY}',
        'Content-Type': 'application/json'
    }

    try:
        # 建立HTTPS连接（忽略SSL证书，测试用）
        context = ssl._create_unverified_context()
        conn = http.client.HTTPSConnection(DOUBAO_HOST, context=context)
        # 发送POST请求
        conn.request("POST", DOUBAO_PATH, payload, headers)
        
        # 获取响应
        res = conn.getresponse()
        data = res.read().decode("utf-8")
        conn.close()
        
        # 解析响应
        result = json.loads(data)
        if res.status == 200 and "choices" in result:
            return result["choices"][0]["message"]["content"].strip()
        else:
            error_msg = result.get('error', {}).get('message', '未知错误')
            return f"豆包API调用失败 [{res.status}]：{error_msg}"

    except http.client.HTTPException as e:
        return f"HTTP连接错误：{str(e)[:80]}"
    except json.JSONDecodeError:
        return "响应解析失败：非JSON格式"
    except Exception as e:
        return f"调用异常：{str(e)[:80]}"

# ========== 聊天预测（扩展：支持切换本地模型/豆包API） ==========
def chat(sentence='你好', use_doubao=True):
    """
    聊天回复函数
    :param sentence: 用户输入
    :param use_doubao: True=使用豆包API，False=使用本地Seq2Seq模型
    :return: 回复文本
    """
    # 使用豆包API
    if use_doubao:
        return call_doubao_api(sentence)
    
    # 使用本地模型（原有逻辑完全保留）
    try:
        # 1. 校验词典文件是否存在
        dict_file = os.path.join(data_path, 'all_dict.txt')
        if not os.path.exists(dict_file):
            return f"词典文件不存在：{dict_file}"
        
        # 2. 初始化哈希表（移除encoding，适配低版本TF）
        table = tf.lookup.StaticHashTable(
                    initializer=tf.lookup.TextFileInitializer(
                        dict_file,  # 绝对路径
                        tf.string,
                        tf.lookup.TextFileIndex.WHOLE_LINE,
                        tf.int64,
                        tf.lookup.TextFileIndex.LINE_NUMBER
                    ),
                    default_value=CONST['_UNK'] - len(CONST)
                )

        # 3. 实例化编码器/解码器（参数完全匹配你的Seq2Seq）
        vocab_size = table.size().numpy() + len(CONST)
        encoder = Encoder(vocab_size, embedding_dim, hidden_dim)
        decoder = Decoder(vocab_size, embedding_dim, hidden_dim)
        optimizer = tf.keras.optimizers.Adam()
        
        # 4. 模型加载（保留原逻辑，缺失则提示）
        checkpoint = tf.train.Checkpoint(optimizer=optimizer, encoder=encoder, decoder=decoder)
        latest_ckpt = tf.train.latest_checkpoint(checkpoint_path)
        if latest_ckpt:
            checkpoint.restore(latest_ckpt).expect_partial()  # 忽略未加载的参数警告
        else:
            return f"模型文件缺失（临时回复）：{checkpoint_path}"

        # 5. 句子预处理（原逻辑不变）
        sentence = '_BOS' + sentence + '_EOS'
        with open(dict_file, 'r', encoding='utf-8') as f:
            all_dict = f.read().split()
        word2id = {j: i+len(CONST) for i, j in enumerate(all_dict)}
        word2id.update(CONST)
        id2word = dict(zip(word2id.values(), word2id.keys()))

        for i in ['_EOS', '_BOS']:
            add_word(i)
        inputs = [word2id.get(i, CONST['_UNK']) for i in lcut(sentence)]
        inputs = tf.keras.preprocessing.sequence.pad_sequences(
            [inputs], maxlen=MAX_LENGTH, padding='post', value=CONST['_PAD'])
        inputs = tf.convert_to_tensor(inputs)
        result = ''

        # 6. 编码（严格匹配你的Encoder.call参数）
        enc_out, enc_hidden = encoder(inputs)
        
        # 7. 解码（严格匹配你的Decoder.call参数）
        dec_hidden = enc_hidden
        dec_input = tf.expand_dims([word2id['_BOS']], 0)

        for t in range(MAX_LENGTH):
            predictions, dec_hidden, attention_weights = decoder(dec_input, dec_hidden, enc_out)
            predicted_id = tf.argmax(predictions[0]).numpy()
            
            if id2word.get(predicted_id, '_UNK') == '_EOS': 
                break
            result += id2word.get(predicted_id, '_UNK')
            dec_input = tf.expand_dims([predicted_id], 0)
        
        return result
    except Exception as e:
        # 打印完整错误，方便排查
        print(f"本地模型chat函数报错详情：{str(e)}")
        return f"本地模型内部错误：{str(e)[:80]}"

# ========== Flask接口（扩展：支持切换模型） ==========
app = Flask(__name__, static_url_path='/static')

@app.route('/message', methods=['POST'])
def reply():
    try:
        # 兼容JSON和Form两种传参方式，新增use_doubao参数
        if request.is_json:
            req_msg = request.json.get('msg', '')
            use_doubao = request.json.get('use_doubao', True)  # 默认使用豆包API
        else:
            req_msg = request.form.get('msg', '')
            use_doubao = request.form.get('use_doubao', 'true').lower() == 'true'
        
        if not req_msg:
            return jsonify({'text': '请输入聊天内容～'})
        
        # 调用chat函数，传入模型切换参数
        res_msg = chat(req_msg, use_doubao=use_doubao)
        res_msg = res_msg.replace('_UNK', '^_^').strip()
        
        # 空回复兜底
        if not res_msg:
            res_msg = '我们来聊聊天吧～'
        
        return jsonify({'text': res_msg})
    except Exception as e:
        print(f"reply接口报错：{str(e)}")
        return jsonify({'text': f'接口已通！错误详情：{str(e)[:50]}'}), 200

@app.route("/")
def index(): 
    return render_template('index.html')

# ========== 启动服务 ==========
if (__name__ == '__main__'): 
    # 打印关键配置，方便排查
    print(f"📝 词典路径：{os.path.join(data_path, 'all_dict.txt')}")
    print(f"🔧 本地模型路径：{checkpoint_path}")
    print(f"🔑 豆包API Key：{DOUBAO_API_KEY[:8]}****{DOUBAO_API_KEY[-4:]}")
    print(f"🤖 默认使用：豆包API（可通过use_doubao参数切换）")
    # 启动服务（保留原端口/主机，打开debug）
    app.run(host='127.0.0.1', port=8808, debug=True)