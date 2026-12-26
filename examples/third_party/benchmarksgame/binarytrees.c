/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/

   contributed by Kevin Carson
   compilation:
       gcc -O3 -fomit-frame-pointer -funroll-loops -static binary-trees.c -lm
       icc -O3 -ip -unroll -static binary-trees.c -lm

   *reset*

   Changes for simpipe (see README.md): N comes from an input size
   (`small`, the default, is N = 7; `medium` is N = 10, the published
   reference output), pow(2, k) is a shift (no libm, no <malloc.h>), the
   tree building is the region of interest, and the program checks its own
   result and prints one line that ends in a checksum of the check values
   instead of one line per depth. The trees, the allocation pattern and the
   recursion are unchanged.

   Self-check: a perfect binary tree of depth d has 2^(d+1) - 1 nodes, so
   every check value must equal its closed form. Integer arithmetic only.
*/

#include <stdio.h>
#include <stdlib.h>

#include "bench.h"


typedef struct tn {
    struct tn*    left;
    struct tn*    right;
} treeNode;


treeNode* NewTreeNode(treeNode* left, treeNode* right)
{
    treeNode*    new;

    new = (treeNode*)malloc(sizeof(treeNode));
    if (new == NULL) {
        fprintf(stderr, "bg-binarytrees: out of memory\n");
        exit(2);
    }

    new->left = left;
    new->right = right;

    return new;
} /* NewTreeNode() */


long ItemCheck(treeNode* tree)
{
    if (tree->left == NULL)
        return 1;
    else
        return 1 + ItemCheck(tree->left) + ItemCheck(tree->right);
} /* ItemCheck() */


treeNode* BottomUpTree(unsigned depth)
{
    if (depth > 0)
        return NewTreeNode
        (
            BottomUpTree(depth - 1),
            BottomUpTree(depth - 1)
        );
    else
        return NewTreeNode(NULL, NULL);
} /* BottomUpTree() */


void DeleteTree(treeNode* tree)
{
    if (tree->left != NULL)
    {
        DeleteTree(tree->left);
        DeleteTree(tree->right);
    }

    free(tree);
} /* DeleteTree() */


static uint64_t h = CK_INIT;
static int ok = 1;
static long nodes;

/* simpipe: record one check value (instead of printing a line). */
static void record(long trees, unsigned depth, long check)
{
    long want = trees * ((2L << depth) - 1);
    if (check != want)
        ok = 0;
    nodes += check;
    h = ck_add(h, trees);
    h = ck_add(h, depth);
    h = ck_add(h, check);
}


int main(int argc, char* argv[])
{
    static const char *const prog = "bg-binarytrees";
    static const unsigned n_for[] = {7, 10};
    unsigned   N, depth, minDepth, maxDepth, stretchDepth;
    treeNode   *stretchTree, *longLivedTree, *tempTree;
    int size = bench_size(argc, argv, prog);

    N = n_for[size];

    minDepth = 4;

    if ((minDepth + 2) > N)
        maxDepth = minDepth + 2;
    else
        maxDepth = N;

    stretchDepth = maxDepth + 1;

    simpipe_roi(1);
    stretchTree = BottomUpTree(stretchDepth);
    record(1, stretchDepth, ItemCheck(stretchTree));

    DeleteTree(stretchTree);

    longLivedTree = BottomUpTree(maxDepth);

    for (depth = minDepth; depth <= maxDepth; depth += 2)
    {
        long    i, iterations, check;

        iterations = 1L << (maxDepth - depth + minDepth);

        check = 0;

        for (i = 1; i <= iterations; i++)
        {
            tempTree = BottomUpTree(depth);
            check += ItemCheck(tempTree);
            DeleteTree(tempTree);
        } /* for(i = 1...) */

        record(iterations, depth, check);
    } /* for(depth = minDepth...) */

    record(1, maxDepth, ItemCheck(longLivedTree));
    simpipe_roi(0);
    DeleteTree(longLivedTree);

    if (!ok)
        bench_fail(prog, "a tree has the wrong number of nodes");
    printf("%s %s depth=%u nodes=%ld checksum=%016llx\n", prog, size_names[size], maxDepth, nodes,
           (unsigned long long)h);
    return 0;
} /* main() */
