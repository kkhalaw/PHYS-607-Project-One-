import math
#Using the left Riemann Sum to approximate the mass of an isotope after decay over a set interval. 

t_half = float(input("What is the half life of your radioactive isotope?"))
Initial_M = float(input("What is the initial mass of your radioactive isotope?"))

k = math.log(2) / t_half

Final_M = Initial_M * math.e**(-k * t)


Array = [0,20,40,60,80,100,120]

y1, y2, y3 = Array[0:3]

#subdivide the interval [a, b] into n subintervals:
#[0, 20, 40]
#[40, 60, 80]
#[80, 100, 120]

b = 120
a = 0
n = 3 


def calc_mt(t):
    return Initial_M * math.e**(-k * t)


#Giving it an indeterminate amount of arguments, creates a tuple of inputs. 
#the tuple should be broken up and input into the sum function as an argument for calc_mt
def riemann_left(*args):
    return width * sum(calc_mt(t) for t in args)


width = ((b-a) / n)

print()






