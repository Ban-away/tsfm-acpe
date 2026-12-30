import score61 as main
import middle61 as mid
import pandas as pd
import numpy as np
if __name__=='__main__':
    assert __debug__
    main.s.frozen(True)
    rows=[];qa=[]
    for tag in main.s.tags:main.evaluate(tag,rows,qa,mid.get,['M'])
    assert len(rows)==240 and len(qa)==8
    cols=pd.read_csv(main.D/'effects.csv',nrows=0).columns
    df=pd.DataFrame(rows,columns=cols)
    assert np.isfinite(df.select_dtypes('number')).all().all()
    pd.DataFrame(qa,columns='clock model branch windows native'.split()).to_csv(main.D/'middle_checks.csv',index=False)
    df.to_csv(main.D/'middle.csv',index=False,float_format='%.16g')
