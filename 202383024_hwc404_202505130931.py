# -*- coding: utf-8 -*-
'''
请只在 "
##########start 下面可以改动

##########end 上面可以改动 "

中间部分作答，作答行数自由调整


题目
给你一个整数 n ，请你找出并返回第 n 个 丑数 。

丑数 就是只包含质因数2、3 和/或5的正整数。



示例 1：

输入：n = 10
输出：12
解释：[1, 2, 3, 4, 5, 6, 8, 9, 10, 12] 是由前 10 个丑数组成的序列。
示例 2：

输入：n = 1
输出：1
解释：1 通常被视为丑数。
'''

def TEST_DO_NOT_CHANGE(n):
    rlt = None
    ##########start下面可以改动
    num=1
    count=0

    while count<n:
        current=num

        p=[2,3,5]
        for i in p:
            if current%i==0:
                current=current/i
                if current==1:
                    count+=1
                    if count==num:
                        rlt=num
                        break
        num+=1
    rlt=num

    ##########end 上面可以改动 "
    return rlt

if __name__ == "__main__":
    print(TEST_DO_NOT_CHANGE(10))
    print(TEST_DO_NOT_CHANGE(5))

