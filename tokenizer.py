with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

#print(len(text))
#print(text[:500])

unichar =  sorted(set(text))

def encode(s):
    return [unichar.index(c) for c in s]

def decode(tokens):
    return ''.join([unichar[i] for i in tokens])

#print(encode("Hello world"))
#print(decode(encode("Hello world")))

#assert decode(encode("Hello world")) == "Hello world"
#assert decode(encode(text)) == text