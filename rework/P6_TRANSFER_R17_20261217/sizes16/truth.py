"""Oracle truncated concordance for bivariate normal log-time and score."""
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.optimize import brentq
from math import exp,sqrt,pi,log
from worlds import MU
def nominal():
    def mass(u):
        return quad(lambda v:exp(-v*v/2)/sqrt(2*pi)*ndtr(MU-v),-12,u,epsabs=1e-13)[0]
    return exp(brentq(lambda u:mass(u)-.8*32/58,-6,6))
def concordance(r,tau):
    if r is None:return None
    def density(d):return exp(-d*d/2)*ndtr(sqrt(2)*log(tau)+d)
    slope=r/sqrt(1-r*r)
    return quad(lambda d:density(d)*ndtr(slope*d),0,12,epsabs=1e-13)[0]/quad(density,0,12,epsabs=1e-13)[0]
def corr(goal,tau):
    return brentq(lambda r:concordance(r,tau)-goal,-.95,.95)
