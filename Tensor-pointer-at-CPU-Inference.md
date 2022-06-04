<img width="516" alt="image" src="https://user-images.githubusercontent.com/74940000/171996938-e13d8fda-6209-48c1-b3a9-698f7b42da65.png">

Seems that AT_DISPATCH_FLOATING_TYPES give wrong address to my pointer...

<img width="916" alt="image" src="https://user-images.githubusercontent.com/74940000/171998696-440dcb21-2d33-42d3-a8ee-9ac40359b798.png">

Also tried input.data<float>(), 

<img width="1435" alt="image" src="https://user-images.githubusercontent.com/74940000/172001184-64dfd7a9-1de6-4cf4-bc46-6da2cb68fdf7.png">

Seems address is right, but still segment fault...