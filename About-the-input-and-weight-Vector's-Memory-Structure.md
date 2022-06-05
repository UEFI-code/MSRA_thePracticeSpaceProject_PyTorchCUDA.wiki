The code in myLinearGPU.cu, we can see the 'input.data<scalar_t>()', 'weights.data<scalar_t>()', and this is a scalar_t* pointer type, So what is that Memory's Structure?

Maybe input.data memory Pure Linear like [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]? 

And weights.data memory Pure Linear like [cellA-1, cellA-2, cellA-3, ... cellA-10, cellB-1, cellB-2, cellB-3, ...]?

Let's see the Experiment Code and Results:

```CPP
void *pGPUinput = 0, *pGPUweights = 0;

AT_DISPATCH_FLOATING_TYPES(input.type(), "mylinear_cuda_forward", ([&] { pGPUinput = input.data<scalar_t>(); pGPUweights = weights.data<scalar_t>(); }));

float *pCPUinput = (float *)malloc(sizeof(float) * M * K);
float *pCPUweights = (float *)malloc(sizeof(float) * K * N);

cudaMemcpy((void *)pCPUinput, (void *)pGPUinput, sizeof(float) * M * K, cudaMemcpyDeviceToHost);
cudaMemcpy((void *)pCPUweights, (void *)pGPUweights, sizeof(float) * K * N, cudaMemcpyDeviceToHost);

for(int i=0; i < M*K; i++)
    printf("input.data[%d] = %f\tweights.data[%d] = %f\n", i, pCPUinput[i], i, pCPUweights[i]);
```

```Python
Neurons = 5
SynapseEachNeurons = 10
BatchSize = 4

weight = nn.Parameter(torch.randn(Neurons, SynapseEachNeurons)).cuda()

x1 = torch.ones(1, SynapseEachNeurons)
x2 = torch.ones(1, SynapseEachNeurons) * 2
x3 = torch.ones(1, SynapseEachNeurons) * 3
x4 = torch.ones(1, SynapseEachNeurons) * 4

x = torch.cat([x1, x2, x3, x4], 0).cuda()

y = myLinear_cuda.forward(x, weight)
```

<img width="908" alt="image" src="https://user-images.githubusercontent.com/74940000/171974582-445ddf50-f1f8-4585-89fe-4a3173c2bc1e.png">

<img width="1205" alt="image" src="https://user-images.githubusercontent.com/74940000/171974605-e9833149-8529-494b-ade9-906b436bbeaa.png">

The memory structure is float linear array, and my Guess is right😎

But wait, what is AT_DISPATCH_FLOATING_TYPES?

After Read the PyTorch's Document, I think AT_DISPATCH_FLOATING_TYPES influence the "scalar_t" type.

So, the code also can write like:

```Cpp
float *pGPUinput = input.data<float>();
float *pGPUweights = weights.data<float>();
```
