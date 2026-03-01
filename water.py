list=[1,8,6,2,5,4,8,3,7]
water=0
for i in range(0,len(list)):
    for j in range (i,len(list)):
        val=(j-i)*(min(list[i],list[j]))
        if val>water:
            water=val
        else:
            continue
print(water)