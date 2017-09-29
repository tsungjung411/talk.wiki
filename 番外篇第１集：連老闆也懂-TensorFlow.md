# **番外篇第１集：連老闆也懂 TensorFlow**
 
#### ● 何謂 Tensor：
Tensor 就是張量，其實就是「多維度陣列」的代名詞。當我們下次看到 tensor 的時候，就把它看成是「N 維陣列」。
 
　　
#### ● 何謂 Flow：
就是「N 維陣列」在輸入、計算、輸出的節點(Node)間，不斷得在傳遞、流動著，於是就稱為 Flow。
 
　　
#### ● 何謂 TensorFlow：
當我們在處理大數據的時候，通常會有很多輸入特徵值。當這些特徵值聚集在一起，就形成「多維度陣列」。
接著對「多維度陣列」進行處理、分析、轉換等步驟，「多維度陣列」就會在這些步驟中流動著，
於是就可以得到分析結果、統計模型、訓練模型等。
 
　　
#### ● 如何用 TensorFlow 寫一個簡單的 Hello, World 程式？

我們來算算 (1+2)x(3+4) 等於多少
　　
► 用大家都會的 Java 語言來思考
```java
public static void main(String[] args) {
    int expression = (1 + 2) * (3 + 4);
    System.out.println(expression); // =21
}
```

　　
► 改用大家都不會的 TensorFlow 語言來思考
(目前 TensorFlow 主要是用 python 來實作)
```python
import tensorflow as tf

# 建立節點關係
op1 = tf.add(1, 2)
op2 = tf.add(3, 4)
op3 = tf.multiply(op1, op2)

# 當然也可以寫成 
# op3 = tf.multiply(tf.add(1, 2), tf.add(3, 4))

# 建立自己的運算環境。變數值儲存在 session 中
tf.InteractiveSession()
op3.eval() # =21

# 也可以將細節印出來
op1.eval() # =3
op2.eval() # =7
```

有沒有搞錯？這麽簡單...
下次 RD 不敢在對老闆說 TensorFlow 很難了，也沒辦法在摸魚了
因為老闆已經懂 TensorFlow 了...
 
　　
#### ● TensorFlow 其實可看成 API 大集
Google 把常用的 ML API 都包好讓你使用，就如同 Java 大數套件一樣。

假設今天 RD 要實作大數運算，RD 跟老闆抱怨說：「我數學不好」
老闆對 RD 瞪著眼，Java 不是有提供套件嗎？！

老闆親自下廚，寫了一隻簡單的大數運算程式
```java
public static void main(String[] args) {
    // (1111111111 + 2222222222) x (3333333333 + 4444444444)
    BigInteger num1 = BigInteger.valueOf(1111111111L);
    BigInteger num2 = BigInteger.valueOf(2222222222L);
    BigInteger num3 = BigInteger.valueOf(3333333333L);
    BigInteger num4 = BigInteger.valueOf(4444444444L);
    BigInteger op1 = num1.add(num2);
    BigInteger op2 = num3.add(num4);
    BigInteger op3 = op1.multiply(op2);
    System.out.println(op3); // =25925925920740740741
}
```

此時，RD 對老闆越來越崇拜了 m(_ _)m
　　
---
對 TensorFlow 剛入門，若有寫錯，麻煩各位先進不吝指教。