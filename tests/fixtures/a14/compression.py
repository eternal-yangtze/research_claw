"""HOST-WRITTEN TEST FIXTURE. Never represent this file as coding-agent output."""
import math


def build(values,block_size):
    result=[]
    for start in range(0,len(values),block_size):
        block=values[start:start+block_size]
        mean=math.fsum(block)/len(block)
        result.append([mean,math.sqrt(math.fsum((v-mean)**2 for v in block)),len(block)])
    return result


def compare(summary,a,b,block_size):
    center=radius=0.
    for index,(mean,rho,count) in enumerate(summary):
        start=index*block_size
        difference=[a[start+i]-b[start+i] for i in range(count)]
        average=math.fsum(difference)/count
        center+=mean*math.fsum(difference)
        radius+=rho*math.sqrt(math.fsum((value-average)**2 for value in difference))
    padding=1e-7*(1+abs(center)+radius+math.fsum(abs(mean)*count+rho*count for mean,rho,count in summary))
    return [center-radius-padding,center+radius+padding]
