import hashlib

# Читаем текст документа
with open('data/input/plan_dsu.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# Создаем ключ для topic_fragmentation
content = f"{text}:topic_fragmentation"
key = hashlib.md5(content.encode()).hexdigest()

print(f"Ключ кэша для topic_fragmentation: {key}")

# Также проверим, какой ключ был в копии кэша
print(f"Ключ в копии кэша: 98558bfbaed4396f89324107c1c9f8d4")
