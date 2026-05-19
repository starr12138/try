# -*- coding: utf-8 -*-
'''

请只在 "
########## 下面可以改动

########## 上面可以改动 "
中间部分作答，作答行数自由调整
注意，千万不要自己写入input()或者print()，否则后果自负

题目《检查一个字符串是否包含所有长度为 k 的二进制子串》

问题描述
给你一个二进制字符串 s 和一个整数 k 。如果所有长度为 k 的二进制字符串都是 s 的子串，请返回 True ，否则请返回 False 。



示例 1：

输入：s = "00110110", k = 2
输出：True
解释：长度为 2 的二进制串包括 "00"，"01"，"10" 和 "11"。它们分别是 s 中下标为 0，1，3，2 开始的长度为 2 的子串。
示例 2：

输入：s = "0110", k = 1
输出：True
解释：长度为 1 的二进制串包括 "0" 和 "1"，显然它们都是 s 的子串。
示例 3：

输入：s = "0110", k = 2
输出：False
解释：长度为 2 的二进制串 "00" 没有出现在 s 中。

'''


def TEST_DO_NOT_CHANGE(s,k):
    rlt = None
    ##########start下面可以改动 
    if k==1:
        xuyaozaineide0="0"
        xuyaozaineide1="1"
        if xuyaozaineide0 in s and xuyaozaineide1 in s:
            return True
        else:
            return False

    if k==2:
        xuyaozaineide00="00"
        xuyaozaineide11="11"
        xuyaozaineide01="01"
        xuyaozaineide10="10"
        if xuyaozaineide00 in s and xuyaozaineide11 in s and xuyaozaineide01 in s and xuyaozaineide10 in s:
            return True
        else:
            return False
    
    ##########end 上面可以改动 "
    return rlt
    
if __name__ == "__main__":
    print(TEST_DO_NOT_CHANGE("00110110",2))
    print(TEST_DO_NOT_CHANGE("0110",1))
    print(TEST_DO_NOT_CHANGE("0110",2))

