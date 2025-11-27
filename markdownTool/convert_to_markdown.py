#!/usr/bin/env python3

def convert_newlines_to_markdown(input_file="test.txt", output_file="test.md"):
    """将文本文件中的\n转换为markdown格式的换行（两个空格+换行）"""
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 将字面字符串\n替换为真正的换行符
        markdown_content = content.replace('\\n', '\n')
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(markdown_content)
        
        print(f"转换完成: {input_file} -> {output_file}")
        
    except FileNotFoundError:
        print(f"文件 {input_file} 不存在")
    except Exception as e:
        print(f"转换失败: {e}")

if __name__ == "__main__":
    convert_newlines_to_markdown()