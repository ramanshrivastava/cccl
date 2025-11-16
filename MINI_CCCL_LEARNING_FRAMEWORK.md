# Mini-CCCL Learning Framework
## Building CUDA Core Compute Libraries from Scratch
### A Historically-Grounded, Reasoning-Based Approach

---

## 📋 Table of Contents
1. [Quick Reference](#quick-reference)
2. [Project Philosophy](#project-philosophy)
3. [What You'll Learn](#what-youll-learn)
4. [Architecture Overview](#architecture-overview)
5. [Component Design Details](#component-design-details)
6. [Implementation Roadmap](#implementation-roadmap)
7. [Historical Timeline](#historical-timeline)
8. [ADR Framework](#adr-framework)
9. [Learning Checkpoints](#learning-checkpoints)
10. [Project Structure](#project-structure)
11. [References](#references)

---

## 🎯 Quick Reference

### What's in CCCL (Real Implementation)

**Total Code**: ~400,000+ lines of C++/CUDA

**Main Components**:
- **Thrust** (~130K lines): High-level parallel algorithms
- **CUB** (~100K lines): Low-level block/warp primitives
- **libcudacxx** (~170K lines): CUDA C++ Standard Library

**Algorithms**: 50+ parallel algorithms (reduce, scan, sort, transform, etc.)

**Execution Policies**: 5 backends (CUDA, TBB, OMP, CPP, oneAPI)

**Block Primitives**: 20+ (BlockReduce, BlockScan, BlockSort, WarpReduce, etc.)

**Iterator Types**: 15+ (transform, counting, zip, permutation, etc.)

---

### What Your Mini Version Should Have

**Target Size**: 5,000-10,000 lines of C++/CUDA

**Core Algorithms**: 8-10 (reduce, scan, transform, sort, etc.)

**Execution Policies**: 2 backends (Sequential CPU, CUDA)

**Basic Iterators**: 3-4 (raw pointers, counting, transform)

**Block Primitives**: 3-4 (BlockReduce, BlockScan)

**Memory Management**: Simple device_vector and allocators

---

## 🎓 Project Philosophy

### Learning Goals

This project follows the **"Learn by Building"** philosophy:

1. **Understand parallel algorithm design** - How to think in parallel
2. **Master GPU architecture** - Memory hierarchies, execution model
3. **Template metaprogramming** - C++ compile-time computation
4. **Performance optimization** - Cache, coalescing, occupancy
5. **Library design** - API design, abstraction, extensibility

### Why Build Mini-CCCL?

> "What I cannot create, I do not understand." - Richard Feynman

By implementing CCCL from scratch, you will:
- ✅ Understand how parallel algorithms work at a deep level
- ✅ Learn GPU programming beyond simple kernels
- ✅ Master advanced C++ template techniques
- ✅ Appreciate the complexity of performance-portable libraries
- ✅ Build intuition for parallel algorithm design

### Pedagogical Approach

Each commit includes:
1. **ADR (Architecture Decision Record)** - Why we made this choice
2. **Historical Context** - When/why this was added to CCCL
3. **CPython Comparison** - How real CCCL does it
4. **Trade-offs** - What we gain/lose with our approach
5. **Learning Checkpoint** - Quiz + exercises to solidify understanding

---

## 🏗️ Architecture Overview

```
User Code
    ↓
┌─────────────────────────────────────┐
│   HIGH-LEVEL ALGORITHMS (Thrust)    │  ← Device/host vectors, algorithms
│   • reduce, scan, sort, transform   │
│   • Device/host vectors              │
│   • Execution policies               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   EXECUTION POLICY DISPATCH          │  ← Backend selection
│   • thrust::device (CUDA)            │
│   • thrust::host (Sequential)        │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   BLOCK-LEVEL PRIMITIVES (CUB)      │  ← Cooperative algorithms
│   • BlockReduce, BlockScan           │
│   • WarpReduce, WarpScan             │
│   • Shared memory management         │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   TYPE TRAITS & METAPROGRAMMING     │  ← libcudacxx features
│   • Type traits, iterators           │
│   • std::tuple, std::pair            │
│   • Mathematical functions           │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│   CUDA RUNTIME / CPU THREADS         │  ← Platform layer
└─────────────────────────────────────┘
```

---

## 📊 What You'll Learn

### Phase 1: Fundamentals
- **Parallel algorithm design patterns** (map, reduce, scan, sort)
- **Execution policies** and backend dispatch
- **Iterator concepts** and abstraction
- **Memory management** (host/device allocation)

### Phase 2: GPU Programming
- **CUDA execution model** (grids, blocks, threads, warps)
- **Memory hierarchy** (global, shared, registers, cache)
- **Kernel launch mechanics** and parameter passing
- **Synchronization** primitives and atomics

### Phase 3: Block-Level Primitives
- **Cooperative algorithms** (block/warp-level operations)
- **Shared memory programming** and bank conflicts
- **Warp-level primitives** and shuffle operations
- **Reduction algorithms** (tree-based, warp-reduce)

### Phase 4: Advanced Techniques
- **Template metaprogramming** for compile-time optimization
- **Iterator adaptors** (transform, zip, permutation)
- **Performance tuning** (occupancy, coalescing, tiling)
- **Debugging and profiling** GPU code

---

## 🔧 Component Design Details

### 1. EXECUTION POLICY LAYER (500-800 lines)

**Purpose**: Dispatch algorithms to different backends (CPU/GPU)

**Core Concepts**:
```cpp
// Execution policy tags
struct sequential_execution_policy {};
struct parallel_execution_policy {};
struct cuda_execution_policy {};

// Global policy objects
inline constexpr sequential_execution_policy seq{};
inline constexpr parallel_execution_policy par{};
inline constexpr cuda_execution_policy device{};

// Usage
mini_thrust::reduce(mini_thrust::device, begin, end, init, op);  // GPU
mini_thrust::reduce(mini_thrust::seq, begin, end, init, op);     // CPU
```

**What to implement**:
- Policy tag types
- Policy-based dispatch using `if constexpr` or tag dispatch
- Backend selection at compile-time

**Simplified from CCCL**:
- CCCL has 5+ backends (CUDA, TBB, OMP, CPP, oneAPI)
- We'll implement 2: Sequential CPU + CUDA
- Skip dynamic backend selection (compile-time only)

**CCCL Reference**:
- `thrust/system/detail/generic/select_system.h`
- `thrust/system/cuda/detail/execution_policy.h`
- ~2,000 lines in real CCCL

---

### 2. DEVICE VECTOR (800-1,200 lines)

**Purpose**: RAII wrapper for GPU memory (like `std::vector` for device)

**Core Features**:
```cpp
template <typename T>
class device_vector {
public:
    // Construction/Destruction
    device_vector(size_t n);
    device_vector(const device_vector& other);
    device_vector(device_vector&& other);
    ~device_vector();

    // Element access
    T* data();
    size_t size() const;

    // Iterators
    T* begin();
    T* end();

    // Operations
    void resize(size_t n);
    void clear();

private:
    T* m_data;
    size_t m_size;
    size_t m_capacity;
};

// Also implement host_vector for CPU memory
template <typename T>
class host_vector { /* similar interface */ };
```

**Memory Management**:
```cpp
// Allocator interface
template <typename T>
struct device_allocator {
    T* allocate(size_t n);           // cudaMalloc
    void deallocate(T* ptr, size_t n); // cudaFree
};

template <typename T>
struct host_allocator {
    T* allocate(size_t n);           // malloc/new
    void deallocate(T* ptr, size_t n); // free/delete
};
```

**Simplified from CCCL**:
- No fancy allocator customization
- No asynchronous operations (cudaMallocAsync)
- Simple resize/capacity growth strategy

**CCCL Reference**:
- `thrust/device_vector.h` (~400 lines)
- `thrust/detail/vector_base.h` (~800 lines)
- `thrust/device_allocator.h` (~200 lines)

---

### 3. PARALLEL ALGORITHMS - REDUCE (600-1,000 lines)

**Purpose**: Parallel reduction (sum, max, min, custom binary op)

**Algorithm Design**:

**CPU Version** (Sequential):
```cpp
template <typename InputIt, typename T, typename BinaryOp>
T reduce_sequential(InputIt first, InputIt last, T init, BinaryOp op) {
    T result = init;
    for (auto it = first; it != last; ++it) {
        result = op(result, *it);
    }
    return result;
}
```

**GPU Version** (Two-phase reduction):
```cpp
// Phase 1: Block-level reduction (each block reduces its chunk)
template <typename T, typename BinaryOp>
__global__ void reduce_kernel(const T* input, T* output,
                              size_t n, BinaryOp op) {
    // Shared memory for block reduction
    __shared__ T shared[BLOCK_SIZE];

    // Each thread loads element
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = (i < n) ? input[i] : T{};
    __syncthreads();

    // Tree-based reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] = op(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }

    // Write block result
    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}

// Phase 2: CPU reduces block results
template <typename InputIt, typename T, typename BinaryOp>
T reduce_cuda(InputIt first, InputIt last, T init, BinaryOp op) {
    size_t n = last - first;
    int num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Allocate temporary storage for block results
    T* d_block_results;
    cudaMalloc(&d_block_results, num_blocks * sizeof(T));

    // Launch kernel
    reduce_kernel<<<num_blocks, BLOCK_SIZE>>>(first, d_block_results, n, op);

    // Copy block results to host and reduce
    std::vector<T> h_block_results(num_blocks);
    cudaMemcpy(h_block_results.data(), d_block_results,
               num_blocks * sizeof(T), cudaMemcpyDeviceToHost);

    cudaFree(d_block_results);

    // Final reduction on CPU
    return reduce_sequential(h_block_results.begin(),
                            h_block_results.end(), init, op);
}
```

**Optimizations to Skip (for MVP)**:
- Warp-level primitives (`__shfl_down_sync`)
- Vectorized loads (LDG)
- Multiple items per thread
- Kernel fusion

**CCCL Reference**:
- `thrust/reduce.h` (interface)
- `thrust/system/cuda/detail/reduce.h` (~1,500 lines with optimizations)
- `cub/device/device_reduce.cuh` (~2,000 lines)

**Learning Outcomes**:
- Understand tree-based reduction
- Learn shared memory programming
- Grasp two-phase parallel patterns
- Appreciate performance trade-offs

---

### 4. PARALLEL ALGORITHMS - SCAN (800-1,500 lines)

**Purpose**: Parallel prefix sum (inclusive/exclusive scan)

**Algorithm**: Blelloch scan (work-efficient)

**CPU Version**:
```cpp
template <typename InputIt, typename OutputIt, typename T, typename BinaryOp>
void scan_sequential(InputIt first, InputIt last,
                    OutputIt result, T init, BinaryOp op) {
    if (first == last) return;

    T sum = init;
    for (auto it = first; it != last; ++it, ++result) {
        sum = op(sum, *it);
        *result = sum;
    }
}
```

**GPU Version** (Simplified - single block for MVP):
```cpp
template <typename T, int BLOCK_SIZE, typename BinaryOp>
__global__ void scan_kernel(const T* input, T* output, size_t n, BinaryOp op) {
    __shared__ T temp[2 * BLOCK_SIZE];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load input into shared memory
    temp[tid] = (i < n) ? input[i] : T{};
    __syncthreads();

    // Up-sweep phase (reduce)
    for (int stride = 1; stride < BLOCK_SIZE; stride *= 2) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < BLOCK_SIZE) {
            temp[index] = op(temp[index - stride], temp[index]);
        }
        __syncthreads();
    }

    // Down-sweep phase (distribute)
    if (tid == 0) temp[BLOCK_SIZE - 1] = T{};
    __syncthreads();

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        int index = (tid + 1) * stride * 2 - 1;
        if (index < BLOCK_SIZE) {
            T t = temp[index - stride];
            temp[index - stride] = temp[index];
            temp[index] = op(temp[index], t);
        }
        __syncthreads();
    }

    // Write output
    if (i < n) output[i] = temp[tid];
}
```

**For Multi-Block** (Phase 2):
- Scan each block independently
- Scan block sums
- Add block sums to each block's elements

**CCCL Reference**:
- `thrust/scan.h`
- `cub/device/device_scan.cuh` (~3,000 lines with all optimizations)
- `cub/block/block_scan.cuh` (~2,000 lines)

---

### 5. BLOCK-LEVEL PRIMITIVES - BlockReduce (500-800 lines)

**Purpose**: Cooperative reduction within a thread block

**Design**:
```cpp
template <typename T, int BLOCK_THREADS>
class BlockReduce {
public:
    // Shared memory storage type
    struct TempStorage {
        T data[BLOCK_THREADS];
    };

    // Constructor
    __device__ BlockReduce(TempStorage& temp_storage)
        : m_temp_storage(temp_storage) {}

    // Reduction operations
    template <typename BinaryOp>
    __device__ T Reduce(T input, BinaryOp op) {
        int tid = threadIdx.x;

        // Store input in shared memory
        m_temp_storage.data[tid] = input;
        __syncthreads();

        // Tree-based reduction
        for (int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                m_temp_storage.data[tid] =
                    op(m_temp_storage.data[tid],
                       m_temp_storage.data[tid + stride]);
            }
            __syncthreads();
        }

        // Thread 0 has the result
        return m_temp_storage.data[0];
    }

    // Convenience methods
    __device__ T Sum(T input) {
        return Reduce(input, [](T a, T b) { return a + b; });
    }

private:
    TempStorage& m_temp_storage;
};
```

**Usage Example**:
```cpp
template <int BLOCK_SIZE>
__global__ void example_kernel(int* data, int* result) {
    using BlockReduceT = BlockReduce<int, BLOCK_SIZE>;

    __shared__ typename BlockReduceT::TempStorage temp_storage;

    int thread_data = data[threadIdx.x];

    int block_sum = BlockReduceT(temp_storage).Sum(thread_data);

    if (threadIdx.x == 0) {
        result[blockIdx.x] = block_sum;
    }
}
```

**Optimizations to Add Later**:
- Warp-level reductions using `__shfl_down_sync`
- Multiple items per thread
- Algorithm selection (RAKING vs WARP_REDUCTIONS)

**CCCL Reference**:
- `cub/block/block_reduce.cuh` (~1,200 lines)
- Multiple algorithm implementations

---

### 6. ITERATOR ABSTRACTION (600-1,000 lines)

**Purpose**: Decouple algorithms from data structures

**Core Iterator Types**:

**1. Pointer Iterator** (already supported by raw pointers)

**2. Counting Iterator**:
```cpp
template <typename T>
class counting_iterator {
public:
    using value_type = T;
    using difference_type = std::ptrdiff_t;

    __host__ __device__
    counting_iterator(T init) : m_value(init) {}

    __host__ __device__
    T operator*() const { return m_value; }

    __host__ __device__
    counting_iterator& operator++() {
        ++m_value;
        return *this;
    }

    __host__ __device__
    counting_iterator operator+(difference_type n) const {
        return counting_iterator(m_value + n);
    }

private:
    T m_value;
};

// Usage: generate sequence [0, 1, 2, ..., n-1]
auto it = counting_iterator<int>(0);
```

**3. Transform Iterator**:
```cpp
template <typename Iterator, typename UnaryFunc>
class transform_iterator {
public:
    using value_type = /* result of UnaryFunc */;

    __host__ __device__
    transform_iterator(Iterator iter, UnaryFunc func)
        : m_iter(iter), m_func(func) {}

    __host__ __device__
    auto operator*() const {
        return m_func(*m_iter);
    }

    __host__ __device__
    transform_iterator& operator++() {
        ++m_iter;
        return *this;
    }

private:
    Iterator m_iter;
    UnaryFunc m_func;
};

// Usage: transform on-the-fly without storage
auto it = transform_iterator(data.begin(), [](int x) { return x * 2; });
```

**CCCL Reference**:
- `thrust/iterator/counting_iterator.h` (~300 lines)
- `thrust/iterator/transform_iterator.h` (~400 lines)
- `thrust/iterator/iterator_adaptor.h` (~1,000 lines - base class)

---

### 7. TYPE TRAITS & METAPROGRAMMING (400-600 lines)

**Purpose**: Compile-time type manipulation and optimization

**Basic Traits**:
```cpp
// Check if type is trivially copyable (for memcpy optimization)
template <typename T>
struct is_trivially_copyable {
    static constexpr bool value = std::is_trivially_copyable_v<T>;
};

// Iterator category detection
template <typename Iterator>
struct iterator_category {
    using type = typename std::iterator_traits<Iterator>::iterator_category;
};

// Check if random access iterator
template <typename Iterator>
constexpr bool is_random_access_iterator_v =
    std::is_same_v<typename iterator_category<Iterator>::type,
                   std::random_access_iterator_tag>;
```

**Enable-If Dispatch**:
```cpp
// Optimized copy for trivially copyable types
template <typename T>
std::enable_if_t<is_trivially_copyable<T>::value>
copy_impl(T* dst, const T* src, size_t n) {
    cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice);
}

// Generic copy for non-trivial types
template <typename T>
std::enable_if_t<!is_trivially_copyable<T>::value>
copy_impl(T* dst, const T* src, size_t n) {
    // Element-wise copy kernel
    copy_kernel<<<...>>>(dst, src, n);
}
```

**CCCL Reference**:
- `thrust/type_traits/*.h` (~3,000 lines total)
- `libcudacxx/include/cuda/std/type_traits` (~10,000 lines)

---

## 📅 Implementation Roadmap

### Phase 1: CPU Backend Foundation (Est. 8 commits, ~2,000 lines)

**Goal**: Implement sequential CPU versions of core algorithms

**Historical Context**: Thrust originally supported only CUDA, added CPU backends in v1.3 (2010)

| Commit | Feature | Lines | Learning Focus | Historical Note |
|--------|---------|-------|----------------|-----------------|
| 1.1 | Project structure + execution policies | 200 | Tag dispatch, policy design | Thrust 1.0 (2009) - CUDA only |
| 1.2 | host_vector implementation | 300 | RAII, allocators | STL vector design (1994) |
| 1.3 | Sequential reduce algorithm | 250 | Reduction pattern | Classic parallel pattern |
| 1.4 | Sequential transform algorithm | 200 | Map pattern | STL transform (1994) |
| 1.5 | Sequential scan algorithm | 350 | Prefix sum, Blelloch | Guy Blelloch (1990) |
| 1.6 | Counting iterator | 200 | Iterator adaptors | Boost iterator (2003) |
| 1.7 | Transform iterator | 250 | Lazy evaluation | Boost iterator (2003) |
| 1.8 | Basic type traits | 250 | SFINAE, enable_if | C++11 type traits (2011) |

**Checkpoint 1**:
- Implement CPU-only reduce, transform, scan
- Understand iterator patterns
- Quiz on reduction trees and prefix sums

---

### Phase 2: CUDA Backend Basics (Est. 10 commits, ~2,500 lines)

**Goal**: Add CUDA support for core algorithms

**Historical Context**: CUDA introduced in 2007, Thrust in 2009 as high-level GPU library

| Commit | Feature | Lines | Learning Focus | Historical Note |
|--------|---------|-------|----------------|-----------------|
| 2.1 | device_vector implementation | 400 | CUDA memory API, RAII | Thrust 1.0 (2009) |
| 2.2 | CUDA execution policy | 200 | Kernel launch, grid config | CUDA 1.0 (2007) |
| 2.3 | Simple transform kernel | 250 | CUDA kernel basics, parallelism | Map pattern on GPU |
| 2.4 | Shared memory basics | 300 | Shared memory, `__syncthreads` | CUDA memory hierarchy |
| 2.5 | Single-block reduce kernel | 350 | Tree reduction, shared mem | Parallel reduction pattern |
| 2.6 | Multi-block reduce | 400 | Two-phase reduction | Device-wide algorithms |
| 2.7 | Single-block scan kernel | 400 | Blelloch scan on GPU | Work-efficient scan |
| 2.8 | Multi-block scan | 500 | Scan of scans pattern | CUB DeviceScan (2013) |
| 2.9 | Error handling & debugging | 200 | CUDA error checking | Production robustness |
| 2.10 | Performance measurement | 300 | CUDA events, timing | Profiling basics |

**Checkpoint 2**:
- Implement GPU reduce, transform, scan
- Understand CUDA execution model
- Measure and compare CPU vs GPU performance
- Quiz on shared memory and synchronization

---

### Phase 3: Block-Level Primitives (Est. 6 commits, ~1,800 lines)

**Goal**: Implement CUB-style cooperative algorithms

**Historical Context**: CUB created in 2013 as low-level complement to Thrust

| Commit | Feature | Lines | Learning Focus | Historical Note |
|--------|---------|-------|----------------|-----------------|
| 3.1 | BlockReduce (tree-based) | 300 | Block-level cooperation | CUB 1.0 (2013) |
| 3.2 | BlockReduce (warp-level) | 350 | Warp shuffles, `__shfl` | Kepler shuffle (2012) |
| 3.3 | BlockScan (Blelloch) | 400 | Cooperative scan | CUB BlockScan |
| 3.4 | WarpReduce primitive | 250 | Warp-level programming | 32-thread warps |
| 3.5 | WarpScan primitive | 300 | Warp-level scan | Warp primitives |
| 3.6 | BlockLoad/BlockStore | 200 | Coalesced access patterns | Memory coalescing |

**Checkpoint 3**:
- Use block primitives in custom kernels
- Understand warp-level programming
- Quiz on shared memory bank conflicts
- Performance tuning exercise

---

### Phase 4: Advanced Iterators (Est. 4 commits, ~1,000 lines)

**Goal**: Implement iterator adaptors for expressiveness

| Commit | Feature | Lines | Learning Focus | Historical Note |
|--------|---------|-------|----------------|-----------------|
| 4.1 | Zip iterator | 300 | Multi-iterator, tuple | Boost zip_iterator |
| 4.2 | Permutation iterator | 250 | Indirect indexing | Gather/scatter |
| 4.3 | Reverse iterator | 150 | Bidirectional iteration | STL reverse_iterator |
| 4.4 | Iterator traits refinement | 300 | SFINAE, tag dispatch | C++ iterator concepts |

**Checkpoint 4**:
- Combine iterators for complex operations
- No-copy transformations
- Quiz on lazy evaluation

---

### Phase 5: Performance Optimization (Est. 6 commits, ~1,500 lines)

**Goal**: Apply real-world optimizations

| Commit | Feature | Lines | Learning Focus | Historical Note |
|--------|---------|-------|----------------|-----------------|
| 5.1 | Occupancy optimization | 250 | Launch bounds, registers | CUDA occupancy calc |
| 5.2 | Coalesced memory access | 300 | Memory access patterns | GPU arch fundamentals |
| 5.3 | Multiple items per thread | 350 | Granularity tuning | CUB agent design |
| 5.4 | Vectorized loads (LDG) | 200 | Cache utilization | Read-only cache |
| 5.5 | Tuning parameters | 250 | Architecture-specific | sm_70, sm_80, etc. |
| 5.6 | Benchmarking suite | 350 | Performance validation | NVBench integration |

**Checkpoint 5**:
- Optimize reduce/scan performance
- Profile with Nsight Compute
- Achieve 50%+ of cuBLAS performance
- Quiz on GPU architecture

---

### Phase 6: Additional Algorithms (Est. 8 commits, ~2,000 lines)

**Goal**: Expand algorithm library

| Commit | Feature | Lines | Learning Focus |
|--------|---------|-------|----------------|
| 6.1 | Sort (radix sort) | 400 | Sorting networks, histograms |
| 6.2 | Unique algorithm | 250 | Predicate-based compaction |
| 6.3 | Partition algorithm | 300 | Stream compaction |
| 6.4 | Copy_if | 200 | Selective copy |
| 6.5 | Binary search | 250 | GPU binary search |
| 6.6 | Merge algorithm | 300 | Merge path |
| 6.7 | Fill and generate | 150 | Initialization patterns |
| 6.8 | For_each | 150 | Parallel execution |

**Checkpoint 6**:
- Implement 5+ algorithms
- Compare performance with CCCL
- Design your own algorithm

---

## 🕰️ Historical Timeline: CCCL Evolution

### CUDA & Thrust Origins (2007-2010)

| Year | Event | Relevance to Mini-CCCL |
|------|-------|------------------------|
| **2007** | CUDA 1.0 released | Foundation: Parallel execution model |
| **2009** | **Thrust 1.0** released | Initial high-level GPU algorithms |
| **2010** | Thrust 1.3 - CPU backends (TBB, OMP) | Multi-backend architecture |

**Key Insight**: Thrust showed that high-level abstractions could match hand-written CUDA performance

---

### CUB & Low-Level Primitives (2013-2015)

| Year | Event | Relevance to Mini-CCCL |
|------|-------|------------------------|
| **2012** | Kepler arch - Warp shuffle instructions | Warp-level programming |
| **2013** | **CUB 1.0** released | Block-level cooperative algorithms |
| **2014** | CUB 1.3 - Device-wide algorithms | Two-tier algorithm design |

**Key Insight**: CUB filled gap between Thrust (high-level) and raw CUDA (low-level)

---

### Modern CCCL (2020-Present)

| Year | Event | Relevance to Mini-CCCL |
|------|-------|------------------------|
| **2020** | libcudacxx created | C++ Standard Library for GPU |
| **2021** | CCCL repository unification | Unified ecosystem |
| **2022** | Hopper arch - Thread block clusters | Next-gen primitives |
| **2024** | CCCL 2.4+ - Modern C++20 support | Latest standards |

---

## 📝 ADR (Architecture Decision Record) Framework

Each major commit includes an ADR following this template:

```markdown
# ADR-XXX: [Decision Title]

**Status**: Accepted
**Date**: 2025-XX-XX
**Commit**: [hash]
**CCCL Reference**: [file:line]

---

## Context

What problem are we solving?
What constraints exist?

## Decision

What approach did we choose?

### Code Example
```cpp
// Our mini-CCCL implementation
[code snippet]
```

## Rationale

### Why This Approach?
1. Reason 1
2. Reason 2

### Alternatives Considered
- **Alternative A**: [why rejected]
- **Alternative B**: [why rejected]

## CCCL Comparison

### What Real CCCL Does
[Explanation + file references]

### What We're Doing Differently
[Simplifications + rationale]

## Historical Evolution
- **Thrust 1.0 (2009)**: [original approach]
- **CUB 1.0 (2013)**: [major change]
- **CCCL 3.0 (2024)**: [modern approach]

## Trade-offs

### Benefits
✅ Benefit 1
✅ Benefit 2

### Limitations
❌ Limitation 1
❌ Limitation 2

## Learning Outcomes

After this commit, you should understand:
1. [Concept 1]
2. [Concept 2]
3. [Concept 3]

## References
- **CCCL**: `/home/user/cccl/[file]:[lines]`
- **Paper**: [if applicable]
- **Documentation**: [links]

## Exercises
1. [Hands-on exercise]
2. [Extension challenge]
3. [Debugging task]
```

---

## 🎯 Learning Checkpoint Template

After each phase:

```markdown
# Phase X Checkpoint: [Phase Name]

## Self-Assessment Quiz

### Conceptual Understanding
1. **Q**: Why did we choose [design decision]?
   - **A**: [expected answer]
   - **Reference**: ADR-XXX

2. **Q**: How does parallel reduction differ from sequential?
   - **A**: [expected answer]

3. **Q**: What is the purpose of `__syncthreads()`?
   - **A**: [expected answer]

### Code Comprehension
1. **Q**: What does this kernel do?
   ```cpp
   [code snippet]
   ```
   - **A**: [explanation]

## Hands-On Exercises

### Exercise 1: Implement Max Reduction
**Task**: Modify reduce to find maximum element
**Difficulty**: ⭐⭐☆☆☆
**Time**: 30 minutes
**Learning Goal**: Understand binary operators

**Hints**:
- Change operator from `+` to `max()`
- What should init value be?

### Exercise 2: Debug Bank Conflicts
**Task**: Fix bank conflict in BlockScan
**Difficulty**: ⭐⭐⭐⭐☆
**Time**: 60 minutes
**Bug**: [intentional bug description]

### Exercise 3: Performance Tuning
**Task**: Optimize reduce for 2x speedup
**Difficulty**: ⭐⭐⭐⭐⭐
**Techniques**: Warp shuffle, multiple items/thread

## Comparative Analysis

### Mini-CCCL vs Real CCCL

| Aspect | Mini-CCCL | Real CCCL | Why Different? |
|--------|-----------|-----------|----------------|
| Lines of code | 500 | 3000 | We skip edge cases |
| Backends | 2 (CPU, CUDA) | 5+ | Learning focus |
| Optimizations | Basic | Extensive | Simplicity |

## Performance Benchmark

Run `make benchmark-phase-X`:

**Expected Results**:
- CPU reduce: ~1 GB/s
- GPU reduce: ~100 GB/s
- GPU scan: ~80 GB/s

**Bottlenecks**:
- Memory bandwidth (not compute)
- Launch overhead for small arrays

**CCCL's Optimizations**:
- Warp intrinsics
- Vectorized loads
- Architecture-specific tuning

## Next Steps

Before Phase X+1, ensure you can:
- ✅ Explain [concept] to someone else
- ✅ Modify code to add [feature]
- ✅ Identify performance bottleneck
- ✅ Read equivalent CCCL code comfortably
```

---

## 📂 Project Structure

```
mini-cccl/
├── README.md                      # Project overview
├── LEARNING_GUIDE.md              # How to use for learning
├── HISTORICAL_TIMELINE.md         # CCCL evolution timeline
│
├── docs/
│   ├── adrs/                      # Architecture Decision Records
│   │   ├── 001-execution-policies.md
│   │   ├── 002-device-vector.md
│   │   ├── 003-reduce-algorithm.md
│   │   └── ...
│   │
│   ├── comparisons/               # Mini vs Real CCCL
│   │   ├── reduce-comparison.md
│   │   ├── scan-comparison.md
│   │   └── ...
│   │
│   ├── diagrams/                  # Visual architecture
│   │   ├── execution-flow.svg
│   │   ├── memory-hierarchy.svg
│   │   └── ...
│   │
│   ├── checkpoints/               # Learning checkpoints
│   │   ├── phase1-cpu-foundation.md
│   │   ├── phase2-cuda-basics.md
│   │   └── ...
│   │
│   └── references/                # CCCL references
│       ├── thrust-algorithms.md
│       ├── cub-primitives.md
│       └── papers.md              # Academic papers
│
├── include/
│   └── mini_cccl/
│       ├── execution_policy.h     # Policy tags
│       ├── host_vector.h          # CPU vector
│       ├── device_vector.h        # GPU vector
│       ├── algorithms/
│       │   ├── reduce.h
│       │   ├── scan.h
│       │   ├── transform.h
│       │   └── ...
│       ├── iterators/
│       │   ├── counting_iterator.h
│       │   ├── transform_iterator.h
│       │   └── ...
│       ├── block/
│       │   ├── block_reduce.cuh
│       │   ├── block_scan.cuh
│       │   └── ...
│       └── type_traits/
│           ├── is_trivially_copyable.h
│           └── ...
│
├── src/
│   ├── execution_policy.cpp       # Policy implementation
│   ├── device_management.cu       # CUDA setup
│   └── ...
│
├── tests/
│   ├── unit/                      # Unit tests per component
│   │   ├── test_reduce.cpp
│   │   ├── test_scan.cu
│   │   └── ...
│   ├── integration/               # End-to-end tests
│   │   ├── test_pipeline.cu
│   │   └── ...
│   └── benchmarks/                # Performance tests
│       ├── bench_reduce.cu
│       ├── bench_scan.cu
│       └── ...
│
├── examples/                      # Usage examples
│   ├── 01-hello-reduce.cu         # Basic reduce
│   ├── 02-transform.cu            # Transform example
│   ├── 03-scan-prefix-sum.cu      # Scan example
│   ├── 04-custom-kernel.cu        # Using block primitives
│   └── ...
│
├── tools/
│   ├── profiler/                  # GPU profiling helpers
│   ├── visualizer/                # Algorithm visualizer
│   └── compare_cccl.py            # Compare with real CCCL
│
└── CMakeLists.txt                 # Build configuration
```

---

## 🔬 Key Design Decisions for Mini Version

### 1. Execution Model
**CCCL**: Dynamic backend selection, multiple parallel frameworks
**Mini-CCCL**: Static compile-time selection (seq, device)
**Rationale**: Simplicity, focus on algorithm understanding

---

### 2. Memory Management
**CCCL**: Fancy allocators, asynchronous allocation, memory pools
**Mini-CCCL**: Simple `cudaMalloc`/`cudaFree`, no async
**Rationale**: Avoid complexity, focus on algorithms

---

### 3. Error Handling
**CCCL**: Full exception support, detailed error messages
**Mini-CCCL**: Simple `cudaGetLastError()` checks
**Rationale**: Production robustness vs learning clarity

---

### 4. Optimizations
**CCCL**: Architecture-specific tuning, multiple algorithm paths
**Mini-CCCL**: Single algorithm, basic optimizations
**Rationale**: Understand fundamentals before optimizing

---

### 5. Type System
**CCCL**: Extensive type traits, perfect forwarding
**Mini-CCCL**: Basic traits, simple template parameters
**Rationale**: C++11/14 level, avoid metaprogramming rabbit hole

---

## 📚 References

### CCCL Source Code
All paths relative to `/home/user/cccl/`:

**Thrust Algorithms**:
- `thrust/reduce.h` - Reduce interface
- `thrust/system/cuda/detail/reduce.h` - CUDA implementation
- `thrust/scan.h` - Scan interface
- `thrust/transform.h` - Transform interface

**CUB Primitives**:
- `cub/block/block_reduce.cuh` - Block reduction
- `cub/block/block_scan.cuh` - Block scan
- `cub/warp/warp_reduce.cuh` - Warp reduction
- `cub/device/device_reduce.cuh` - Device-wide reduce

**libcudacxx**:
- `libcudacxx/include/cuda/std/type_traits` - Type traits
- `libcudacxx/include/cuda/std/iterator` - Iterator utilities

**Examples**:
- `thrust/examples/sum.cu` - Basic reduce example
- `cub/examples/block/example_block_reduce.cu` - Block primitive usage

---

### Academic Papers

**Parallel Algorithms**:
- **Guy Blelloch (1990)**: "Prefix Sums and Their Applications"
- **Harris et al. (2007)**: "Parallel Prefix Sum (Scan) with CUDA"
- **Merrill & Grimshaw (2011)**: "High Performance and Scalable Radix Sort"

**GPU Architecture**:
- **NVIDIA (2023)**: "CUDA C++ Programming Guide"
- **Wong et al. (2010)**: "Demystifying GPU Microarchitecture"

---

### Online Resources

**CUDA Documentation**:
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

**CCCL Documentation**:
- [Thrust Quick Start](https://nvidia.github.io/cccl/thrust/)
- [CUB Documentation](https://nvidia.github.io/cccl/cub/)
- [libcudacxx Guide](https://nvidia.github.io/cccl/libcudacxx/)

**Godbolt Examples**:
- [CCCL on Godbolt](https://cuda.godbolt.org/)

---

## 🎓 Learning Outcomes

By completing Mini-CCCL, you will:

### Technical Skills
✅ **Parallel Algorithm Design** - Map, reduce, scan patterns
✅ **CUDA Programming** - Kernels, memory, synchronization
✅ **C++ Templates** - Metaprogramming, SFINAE, concepts
✅ **Performance Optimization** - Memory coalescing, occupancy
✅ **Library Design** - Abstraction, extensibility, API design

### Conceptual Understanding
✅ **GPU Architecture** - Memory hierarchy, execution model
✅ **Parallel Patterns** - Data vs task parallelism
✅ **Trade-offs** - Simplicity vs performance vs portability
✅ **Software Engineering** - Testing, benchmarking, documentation

### Career Applications
✅ **GPU Computing** - HPC, machine learning, graphics
✅ **Parallel Programming** - Multi-core CPUs, distributed systems
✅ **C++ Expertise** - Modern C++, STL design patterns
✅ **Open Source** - Contributing to CCCL and related projects

---

## 🚀 Getting Started

### Prerequisites
- **C++ Compiler**: GCC 7+, Clang 8+, or MSVC 2019+
- **CUDA Toolkit**: 11.0+ (for GPU support)
- **CMake**: 3.18+
- **Git**: For version control

### Quick Start

```bash
# Clone the mini-CCCL repository (you'll create this)
git clone <your-repo-url>
cd mini-cccl

# Create build directory
mkdir build && cd build

# Configure (CPU only)
cmake .. -DMINI_CCCL_ENABLE_CUDA=OFF

# Or with CUDA support
cmake .. -DMINI_CCCL_ENABLE_CUDA=ON

# Build
cmake --build . -j$(nproc)

# Run tests
ctest --output-on-failure

# Run examples
./examples/01-hello-reduce
```

### First Commit

Start with **Commit 1.1: Project Structure + Execution Policies**

See `docs/adrs/001-execution-policies.md` for full ADR.

---

## 💡 Tips for Success

### 1. **Start Small, Build Incrementally**
- Don't try to implement everything at once
- Each commit should compile and pass tests
- Build intuition through working code

### 2. **Read CCCL Source Code**
- After each implementation, read equivalent CCCL code
- Compare your approach with production implementation
- Understand why CCCL makes certain choices

### 3. **Test Continuously**
- Write tests alongside implementation
- Use CCCL as reference for correctness
- Benchmark against CCCL for performance validation

### 4. **Use Learning Checkpoints**
- Don't skip the quizzes and exercises
- Teaching others solidifies your understanding
- Document your learnings in a journal

### 5. **Embrace Mistakes**
- Debugging GPU code teaches architecture
- Performance issues reveal optimization opportunities
- Failed experiments build intuition

---

## 🎯 Success Metrics

By the end of this project, you should be able to:

### Knowledge
- ✅ Explain parallel reduction in detail
- ✅ Describe CUDA memory hierarchy
- ✅ Design a new parallel algorithm from scratch

### Skills
- ✅ Write performant CUDA kernels
- ✅ Debug GPU code with Nsight
- ✅ Profile and optimize memory access patterns

### Application
- ✅ Contribute to real CCCL repository
- ✅ Implement custom GPU algorithms for your domain
- ✅ Teach others about GPU programming

---

## 📞 Support & Community

### Questions?
- **CCCL Discussions**: [GitHub Discussions](https://github.com/NVIDIA/cccl/discussions)
- **CUDA Forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/gpu-accelerated-libraries/cuda-core-compute-libraries/)
- **Discord**: [NVIDIA Developer Discord](https://discord.gg/nvidiadeveloper)

### Contributing to Real CCCL
After completing Mini-CCCL, consider contributing to the real project:
- [Contributing Guide](https://github.com/NVIDIA/cccl/blob/main/CONTRIBUTING.md)
- [Good First Issues](https://github.com/NVIDIA/cccl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

---

## 🏆 Challenge: Beyond Mini-CCCL

Once you've mastered the basics, extend your implementation:

### Advanced Challenges
1. **Implement radix sort** - Multi-pass sorting algorithm
2. **Add TBB backend** - Learn multi-core CPU programming
3. **Optimize with warp intrinsics** - Leverage `__shfl_*` instructions
4. **Build a custom algorithm** - Solve a domain-specific problem
5. **Contribute to CCCL** - Submit a PR to the real repository

---

## 📖 Recommended Reading Order

1. **Start**: This document (overview)
2. **Phase 1**: CPU foundation (understand algorithms sequentially)
3. **Phase 2**: CUDA basics (parallel execution)
4. **Phase 3**: Block primitives (cooperative algorithms)
5. **Advanced**: Iterators, optimization, custom algorithms

Each phase builds on previous knowledge - don't skip ahead!

---

## 🎉 Conclusion

Building Mini-CCCL is a journey, not a destination. You'll gain:
- Deep understanding of parallel computing
- Practical GPU programming skills
- Appreciation for library design
- Foundation for HPC and ML work

**Remember**: The goal isn't to match CCCL's performance or features, but to *understand* how it works and *why* it's designed that way.

> "The best way to learn is to build." - Every great engineer

Now, let's start coding! 🚀

---

**Next Steps**:
1. Set up your development environment
2. Read ADR-001: Execution Policies
3. Implement Commit 1.1: Project Structure
4. Star the real CCCL repository: [github.com/NVIDIA/cccl](https://github.com/NVIDIA/cccl)

**Happy Learning!** 🎓
