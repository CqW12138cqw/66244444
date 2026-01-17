import os
import sys
from jieba import lcut, add_word
import tensorflow as tf
from Seq2Seq import Encoder, Decoder
from flask import Flask, render_template, request, jsonify
# 导入火山引擎官方SDK
from volcenginesdkruntime import Ark

# ========== 火山引擎豆包SDK配置 ==========
ARK_API_KEY = "f1006142-0418-4c6c-9f08-e762ee7b2d1c"  # 你的API Key
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
# 文本生成模型ID（图片中为doubao-seed-1-6-251015，图文用doubao-seed-1-8-251228）
TEXT_MODEL_ID = "doubao-seed-1-6-251015"
IMAGE_MODEL_ID = "doubao-seed-1-8-251228"

# ========== 原有路径配置 ==========
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
data_path = os.path.join(root_dir, "data", "ids")
checkpoint_path = os.path.join(root_dir, "tmp", "model")

# 原参数保持不变
embedding_dim = 256
hidden_dim = 512
MAX_LENGTH = 50
CONST = {'_BOS': 0, '_EOS': 1, '_PAD': 2, '_UNK': 3}

# ========== 初始化火山引擎SDK客户端 ==========
try:
    # 初始化文本+图文通用客户端
    ark_client = Ark(
        base_url=ARK_BASE_URL,
        api_key=ARK_API_KEY
    )
except Exception as e:
    print(f"SDK客户端初始化失败：{str(e)}")
    ark_client = None

# ========== 基于SDK的文本生成函数（纯文本） ==========
def doubao_text_completion(prompt):
    """使用火山SDK完成纯文本生成"""
    if not ark_client:
        return "豆包SDK客户端初始化失败，请检查配置"
    if not prompt:
        return "请输入提问内容"

    try:
        # 调用图片中官方示例的responses.create接口
        response = ark_client.responses.create(
            model=TEXT_MODEL_ID,
            input=prompt,
            thinking={"type": "disabled"}  # 关闭深度思考（可选）
        )
        # 解析响应结果（SDK返回的对象属性）
        return response.output[0].text.strip()
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg:
            return "API Key无效/未授权"
        elif "404" in error_msg:
            return "模型ID错误或不存在"
        elif "429" in error_msg:
            return "调用频率超限，请稍后重试"
        else:
            return f"文本生成失败：{error_msg[:80]}"

# ========== 基于SDK的图文对话函数 ==========
def doubao_image_chat(prompt, image_url):
    """使用火山SDK完成图文混合对话"""
    if not ark_client:
        return "豆包SDK客户端初始化失败，请检查配置"
    if not prompt or not image_url:
        return "图文对话需要同时传入文字提问和图片URL"

    try:
        # 调用聊天接口（兼容图文）
        response = ark_client.chat.completions.create(
            model=IMAGE_MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        error_msg = str(e)
        return f"图文对话失败：{error_msg[:80]}"

# ========== 统一聊天入口函数 ==========
def chat(sentence='你好', image_url="", use_doubao=True):
    """
    统一聊天函数（支持纯文本/图文，SDK调用）
    :param sentence: 文字提问
    :param image_url: 图片URL（可选）
    :param use_doubao: 是否使用豆包SDK
    :return: 回复文本
    """
    if use_doubao:
        # 图文混合对话
        if image_url:
            return doubao_image_chat(sentence, image_url)
        # 纯文本对话（使用图片中SDK示例接口）
        else:
            return doubao_text_completion(sentence)
    
    # 本地模型（仅纯文本）
    if image_url:
        return "本地模型暂不支持图片识别，请切换豆包SDK模式"
    
    # 原有本地模型逻辑（无修改）
    try:
        dict_file = os.path.join(data_path, 'all_dict.txt')
        if not os.path.exists(dict_file):
            return f"词典文件不存在：{dict_file}"
        
        table = tf.lookup.StaticHashTable(
                    initializer=tf.lookup.TextFileInitializer(
                        dict_file,
                        tf.string,
                        tf.lookup.TextFileIndex.WHOLE_LINE,
                        tf.int64,
                        tf.lookup.TextFileIndex.LINE_NUMBER
                    ),
                    default_value=CONST['_UNK'] - len(CONST)
                )

        vocab_size = table.size().numpy() + len(CONST)
        encoder = Encoder(vocab_size, embedding_dim, hidden_dim)
        decoder = Decoder(vocab_size, embedding_dim, hidden_dim)
        optimizer = tf.keras.optimizers.Adam()
        
        checkpoint = tf.train.Checkpoint(optimizer=optimizer, encoder=encoder, decoder=decoder)
        latest_ckpt = tf.train.latest_checkpoint(checkpoint_path)
        if latest_ckpt:
            checkpoint.restore(latest_ckpt).expect_partial()
        else:
            return f"模型文件缺失：{checkpoint_path}"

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

        enc_out, enc_hidden = encoder(inputs)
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
        print(f"本地模型报错：{str(e)}")
        return f"本地模型错误：{str(e)[:80]}"

# ========== Flask接口 ==========
app = Flask(__name__, static_url_path='/static')

@app.route('/message', methods=['POST'])
def reply():
    try:
        # 解析请求参数
        req_text = ""
        req_image_url = ""
        use_doubao = True

        if request.is_json:
            req_text = request.json.get('text', '')
            req_image_url = request.json.get('image_url', '')
            use_doubao = request.json.get('use_doubao', True)
        else:
            req_text = request.form.get('text', '')
            req_image_url = request.form.get('image_url', '')
            use_doubao = request.form.get('use_doubao', 'true').lower() == 'true'

        # 调用聊天函数
        res_msg = chat(
            sentence=req_text,
            image_url=req_image_url,
            use_doubao=use_doubao
        )
        res_msg = res_msg.replace('_UNK', '^_^').strip()

        # 空回复兜底
        if not res_msg:
            res_msg = '暂无回复内容'

        return jsonify({'text': res_msg})

    except Exception as e:
        print(f"接口报错：{str(e)}")
        return jsonify({'text': f'接口错误：{str(e)[:50]}'}), 200

@app.route("/")
def index(): 
    return render_template('index.html')

# ========== 启动服务 ==========
if (__name__ == '__main__'): 
    # 安装SDK依赖（首次运行自动安装）
    os.system(f"{sys.executable} -m pip install volcenginesdkruntime -i https://pypi.tuna.tsinghua.edu.cn/simple")
    
    print(f"✅ 火山引擎SDK初始化状态：{'成功' if ark_client else '失败'}")
    print(f"🔑 API Key: {ARK_API_KEY[:8]}****{ARK_API_KEY[-4:]}")
    print(f"🔧 文本模型ID: {TEXT_MODEL_ID}")
    print(f"🔧 图文模型ID: {IMAGE_MODEL_ID}")
    print(f"🌐 服务地址：http://127.0.0.1:8808")
    app.run(host='127.0.0.1', port=8808, debug=True)