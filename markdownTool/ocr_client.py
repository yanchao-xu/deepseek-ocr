#!/usr/bin/env python3

import urllib.request
import urllib.parse
import json
from convert_to_markdown import convert_newlines_to_markdown

def ocr_url_to_markdown(url, output_file="test.md"):
    """
    发送URL到OCR API并将返回的文本转换为markdown
    
    Args:
        url: 要处理的文档URL
        output_file: 输出的markdown文件名
    """
    try:
        # 发送POST请求到OCR API
        data = json.dumps({"url": url, "mode": "html"}).encode('utf-8')
        req = urllib.request.Request(
            "http://221.194.152.16:9003/ocr",
            data=data,
            headers={'Content-Type': 'application/json'}
        )
        
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
        
        # 提取text字段
        text_content = result.get("text", "")
        
        # 将文本写入临时文件
        temp_file = "temp_ocr.txt"
        with open(temp_file, 'w', encoding='utf-8') as f:
            f.write(text_content)
        
        # 调用convert_to_markdown转换
        convert_newlines_to_markdown(temp_file, output_file)
        
        return output_file
        
    except urllib.error.URLError as e:
        print(f"API请求失败: {e}")
        return None
    except Exception as e:
        print(f"处理失败: {e}")
        return None

if __name__ == "__main__":
    # 示例使用
    url = "https://file-uploader.dev.bizops.com.cn/public/ceta-app/b546e171-87b0-43d5-8ab3-18abe379ce55"
    result_file = ocr_url_to_markdown(url)
    if result_file:
        print(f"OCR结果已保存到: {result_file}")