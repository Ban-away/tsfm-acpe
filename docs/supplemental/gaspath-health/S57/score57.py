import sys
if __name__=='__main__':
    if sys.argv[1]=='seal':
        from seal57 import freeze
        freeze()
    elif sys.argv[1]=='score':
        from evaluate57 import score
        score()
    else:raise ValueError(sys.argv[1])
