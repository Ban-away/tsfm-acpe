"""Algebraic ceiling of a binary fallback, using aggregate losses only.
Never chooses a block or fits any parameter. Post-analysis, no new test.
"""
from verify import D,pre,reconcile

def limits():
    for tag in ('original','other'):
        m=D[tag]['models'][pre]
        total=m['joint']['mae'][0]
        loss=m['temp']
        possible=loss['R'][0]+loss['O'][0]
        target=.03*3*total  # 1 degC reference scale
        print(tag,'MAE, recoverable (C), fraction, required (C), gap (C)')
        print(total,possible,possible/(3*total),target,target-possible)
        assert possible<target
        # If we only remove the harmful blocks, the remaining improvement over
        # the tail is the unconditional benefit and no loss.
        tail=D[tag]['models']['tail']['temp']['mae'][0]
        assert abs(loss['mae'][0]-possible-(tail-loss['B'][0]))<1.e-10
        for f in ('tcn','rand'):
            x=D[tag]['contrasts'][f+'_ensemble']
            parts=[x[ch]['contribution'][0]/x['joint']['G'][0] for ch in ('speed','pressure','temp')]
            assert abs(sum(parts)-1)<1.e-10
            print(f,'contribution fractions',*parts)


if __name__=='__main__':
    reconcile()
    limits()
