<img width="736" alt="image" src="https://user-images.githubusercontent.com/74940000/172003077-1ac73457-be3c-493e-ba61-6823dbe90bc0.png">

Quiet Slow on obtain the address...

<img width="1435" alt="image" src="https://user-images.githubusercontent.com/74940000/172001184-64dfd7a9-1de6-4cf4-bc46-6da2cb68fdf7.png">

Seems address is right, but still segment fault...

```CPP
auto grad_input = torch::zeros({Batchsize, KasoCellNum}, torch::TensorOptions().device(torch::kCUDA));
```

Finally found the problem, the output buffer alloced on GPU...