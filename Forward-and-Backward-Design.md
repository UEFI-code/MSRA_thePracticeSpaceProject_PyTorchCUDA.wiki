<img width="722" alt="image" src="https://user-images.githubusercontent.com/74940000/171988974-9105ce47-f5c7-4c1c-a6a3-3f7d89d3c335.png">

Backward is quiet Hard than Forward!

<img width="1040" alt="image" src="https://user-images.githubusercontent.com/74940000/171985021-93664211-3c41-4051-b83d-fa4da56204b0.png">

Look at the Code, What is 'input' and 'grad_weights'?

```Cpp
void *pGPUinput, *pGPUweights;

printf("input.size(0) = %d, input.size(1) = %d\n", input.size(0), input.size(1));

AT_DISPATCH_FLOATING_TYPES(input.type(), "mylinear_cuda_forward", ([&] { pGPUinput = input.data<scalar_t>(); pGPUweights = weights.data<scalar_t>(); }));

float *pCPUinput = (float *)malloc(sizeof(float) * input.size(0) * input.size(1));
float *pCPUweights = (float *)malloc(sizeof(float) * weights.size(0) * weights.size(1));

cudaMemcpy((void *)pCPUinput, (void *)pGPUinput, sizeof(float) * input.size(0) * input.size(1), cudaMemcpyDeviceToHost);
cudaMemcpy((void *)pCPUweights, (void *)pGPUweights, sizeof(float) * weights.size(0) * weights.size(1), cudaMemcpyDeviceToHost);

printf("\n----Dump input----\n");

for(int i=0; i < input.size(0) * input.size(1); i++)
    printf("%f\t", pCPUinput[i]);

printf("\n----Dump weights----\n");

for(int i=0; i < weights.size(0) * weights.size(1); i++)
    printf("%f\t", pCPUweights[i]);
```

<img width="1416" alt="image" src="https://user-images.githubusercontent.com/74940000/171987677-43e9314c-f435-4cbd-b7f2-68f7ba182ea2.png">

The last line output from PyTorch is grad_output.

Wow, the input and weights just backup the privious data.

But how grad_weights work? I'll dump it to see.

<img width="1131" alt="image" src="https://user-images.githubusercontent.com/74940000/171988739-868eff3e-94a0-4165-ae35-5616c5c6663b.png">

Even more strange!