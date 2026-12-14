import os
import sys
sys.setrecursionlimit(10000)


def min_cover(adj, n):
    """Exact minimum vertex cover size for graph given by adjacency bitmasks."""
    full = (1 << n) - 1
    memo = {}

    def popcnt(x):
        return bin(x).count("1")

    def matching_lb(mask):
        # size of a greedy maximal matching inside mask = lower bound
        used = 0
        cnt = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if not lsb & used:
                nbrs = adj[v] & mask & ~used & ~lsb
                if nbrs:
                    u = (nbrs & -nbrs).bit_length() - 1
                    used |= lsb | (1 << u)
                    cnt += 1
            m &= ~lsb
        return cnt

    def greedy_ub(mask):
        # greedy by degree, plus endpoints of a maximal matching; take min
        best = popcnt(mask)
        rest = mask
        taken = 0
        while True:
            bv, bd = -1, 0
            m = rest
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                d = popcnt(adj[v] & rest)
                if d > bd:
                    bv, bd = v, d
                m &= ~lsb
            if bd == 0:
                break
            taken += 1
            rest &= ~(1 << bv)
        best = min(best, taken)
        used = 0
        cnt = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if not lsb & used:
                nbrs = adj[v] & mask & ~used & ~lsb
                if nbrs:
                    u = (nbrs & -nbrs).bit_length() - 1
                    used |= lsb | (1 << u)
                    cnt += 2
            m &= ~lsb
        return min(best, cnt)

    def solve(mask):
        # drop isolated vertices
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if adj[v] & mask == 0:
                mask &= ~lsb
            m &= ~lsb
        if mask == 0:
            return 0
        hit = memo.get(mask)
        if hit is not None:
            return hit
        # split into connected components
        first = (mask & -mask).bit_length() - 1
        comp = 0
        stack = [first]
        seen = 1 << first
        while stack:
            v = stack.pop()
            comp |= 1 << v
            nb = adj[v] & mask & ~seen
            while nb:
                lsb = nb & -nb
                seen |= lsb
                stack.append(lsb.bit_length() - 1)
                nb &= ~lsb
        if comp != mask:
            ans = solve(comp) + solve(mask & ~comp)
            memo[mask] = ans
            return ans
        lb = matching_lb(mask)
        ub = greedy_ub(mask)
        if lb >= ub:
            memo[mask] = ub
            return ub
        # leaf reduction: some optimum contains the leaf's neighbour
        m = mask
        leaf_nbr = -1
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = adj[v] & mask
            if nb and nb & (nb - 1) == 0:
                leaf_nbr = nb.bit_length() - 1
                break
            m &= ~lsb
        if leaf_nbr >= 0:
            ans = 1 + solve(mask & ~(1 << leaf_nbr))
            memo[mask] = ans
            return ans
        # branch on a highest-degree vertex v:
        # take v, or leave v and take all its neighbours
        bv, bd = -1, -1
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            d = popcnt(adj[v] & mask)
            if d > bd:
                bv, bd = v, d
            m &= ~lsb
        nbrs = adj[bv] & mask
        take_v = 1 + solve(mask & ~(1 << bv))
        if take_v == lb:  # cannot beat the lower bound
            memo[mask] = take_v
            return take_v
        leave_v = popcnt(nbrs) + solve(mask & ~(nbrs | (1 << bv)))
        ans = take_v if take_v < leave_v else leave_v
        memo[mask] = ans
        return ans

    return solve(full)


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    data = list(map(int, open(os.path.join(in_dir, name)).read().split()))
    it = iter(data)
    total = next(it)
    answers = []
    for _ in range(total):
        n = next(it); m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it); v = next(it)
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(min_cover(adj, n)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


main()
