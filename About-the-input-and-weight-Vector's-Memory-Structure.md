The code in myLearn.cpp, we can see the 'input.data<scalar_t>()', and this is a pointer scalar_t*, So what is that Memory's Structure?

Pure Linear like [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]? 

Let's see the Experiment Code and Results:

```CPP
void *pGPU = 0;
AT_DISPATCH_FLOATING_TYPES(input.type(), "mylinear_cuda_forward", ([&] { pGPU = input.data<scalar_t>(); }));
float *pCPU = (float *)malloc(sizeof(float) * M * K);
cudaMemcpy((void *)pCPU, (void *)pGPU, sizeof(float) * M * K, cudaMemcpyDeviceToHost);
for(int i=0; i < M*K; i++)
    printf("input.data[%d] = %f\n", i, pCPU[i]);
```

<img width="514" alt="image" src="https://user-images.githubusercontent.com/74940000/171877334-708bc082-30ec-4e3f-ba35-a47f4986b424.png">

The memory structure is float array, and my Guess is right😎

But wait, what is AT_DISPATCH_FLOATING_TYPES?
