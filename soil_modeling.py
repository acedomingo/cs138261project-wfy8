import numpy as np

# Variables
thetar = 0.095
thetas = 0.410
alpha = 0.019
n = 1.31
m = 0.237
l = 0.5

# based on vanGenutchen model
def sw_retention(h):
    def abs(x):
        return -x if x < 0 else x

    return thetar + (thetas - thetar)/(1 + (alpha * abs(h))**n)**m

def hydraulic_compatibility(h):
    ks = 6.24
    se = (sw_retention(h) - thetar)/(thetas-thetar) # effective saturation

    return ks * se**l * (1-(1-se**(1/m))**m)**2

def richards_eqn(h):
    ...
    