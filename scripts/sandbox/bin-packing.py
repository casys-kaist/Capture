from dataclasses import dataclass
from random import randint
from pprint import pprint
from copy import deepcopy

import math


def mean(nums: list):
    # Exception handling: Return 0 for empty list
    if len(nums) == 0:
        return 0

    # Calculate sum of numbers
    total = 0
    for num in nums:
        total += num

    # Calculate and return average
    return total / len(nums)


def geomean(nums: list):
    # Exception handling: Return 0 for empty list
    if len(nums) == 0:
        return 0

    # Calculate product of numbers
    product = 1
    for num in nums:
        product *= num

    # Calculate n-th root and return geometric mean
    return math.pow(product, 1 / len(nums))


@dataclass
class BinItem:
    act: int
    kv: int


@dataclass
class Bin:
    act_size: int
    kv_size: int
    remain_act: int
    remain_kv: int
    items: list[BinItem]

    def can_append(self, item: BinItem):
        return self.remain_act >= item.act and self.remain_kv >= item.kv

    def append(self, item: BinItem):
        self.remain_act -= item.act
        self.remain_kv -= item.kv
        self.items.append(item)

    def get_bin_balance(self) -> float:
        used_act = self.act_size - self.remain_act
        used_kv = self.kv_size - self.remain_kv
        min_value = min(used_act, used_kv)
        max_value = max(used_act, used_kv)
        if min_value == 0:
            min_value = 1
        return max_value / float(min_value)

    def get_next_bin_balance(self, item: BinItem) -> float:
        used_act = self.act_size - self.remain_act - item.act
        used_kv = self.kv_size - self.remain_kv - item.kv
        min_value = min(used_act, used_kv)
        max_value = max(used_act, used_kv)
        if min_value == 0:
            min_value = 1
        return max_value / float(min_value)

    def get_bin_util(self) -> float:
        return min(
            (self.act_size - self.remain_act) / float(self.act_size),
            (self.kv_size - self.remain_kv) / float(self.kv_size),
        )

    def __repr__(self):
        return f"Bin(act_size={self.act_size}, kv_size={self.kv_size}, remain_act={self.remain_act}, remain_kv={self.remain_kv}, items={self.items})"


act_size = 6000
kv_size = 4000


def create_bin():
    return Bin(act_size, kv_size, act_size, kv_size, [])


def create_item(
    start_act_range: int, end_act_range: int, start_kv_range: int, end_kv_range: int
):
    return BinItem(
        randint(start_act_range, end_act_range), randint(start_kv_range, end_kv_range)
    )


def create_item_by_blocks(num_blocks: int):
    act = int(num_blocks * act_size / (act_size + kv_size))
    kv = num_blocks - act
    return BinItem(act, kv)


def get_mean_bin_balance(bins: list[Bin]):
    return mean([bin.get_bin_balance() for bin in bins])


def get_mean_bin_util(bins: list[Bin]):
    return mean([bin.get_bin_util() for bin in bins])


def get_bin_stat(name: str, bins: list[Bin]):
    return {
        "name": name,
        "mean_bin_balance": round(get_mean_bin_balance(bins), 2),
        "mean_bin_util": round(get_mean_bin_util(bins), 2),
        "num_bins": len(bins),
    }


def first_fit_no_sort(items: list[BinItem], bins: list[Bin]):
    for item in items:
        for bin in bins:
            if bin.can_append(item):
                bin.append(item)
                break
        else:
            new_bin = create_bin()
            new_bin.append(item)
            bins.append(new_bin)
    return bins


def best_fit_no_sort(items: list[BinItem], bins: list[Bin]):
    for item in items:
        best_bin = None
        for bin in bins:
            if bin.can_append(item):
                if best_bin is None:
                    best_bin = bin
                elif best_bin.get_bin_balance() > bin.get_bin_balance():
                    best_bin = bin
        if best_bin is not None:
            best_bin.append(item)
        else:
            new_bin = create_bin()
            new_bin.append(item)
            bins.append(new_bin)
    return bins


def next_best_fit_no_sort(items: list[BinItem], bins: list[Bin]):
    for item in items:
        best_bin = None
        for bin in bins:
            if bin.can_append(item):
                if best_bin is None:
                    best_bin = bin
                elif best_bin.get_next_bin_balance(item) > bin.get_next_bin_balance(
                    item
                ):
                    best_bin = bin
        if best_bin is not None:
            best_bin.append(item)
        else:
            new_bin = create_bin()
            new_bin.append(item)
            bins.append(new_bin)
    return bins


def first_fit_ascending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=False)
    return first_fit_no_sort(items, bins)


def first_fit_descending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=True)
    return first_fit_no_sort(items, bins)


def first_fit_ascending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=False)
    return first_fit_no_sort(items, bins)


def first_fit_descending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=True)
    return first_fit_no_sort(items, bins)


def best_fit_ascending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=False)
    return best_fit_no_sort(items, bins)


def best_fit_descending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=True)
    return best_fit_no_sort(items, bins)


def best_fit_ascending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=False)
    return best_fit_no_sort(items, bins)


def best_fit_descending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=True)
    return best_fit_no_sort(items, bins)


def next_best_fit_ascending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=False)
    return next_best_fit_no_sort(items, bins)


def next_best_fit_descending_sort_by_kv(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.kv, reverse=True)
    return next_best_fit_no_sort(items, bins)


def next_best_fit_ascending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=False)
    return next_best_fit_no_sort(items, bins)


def next_best_fit_descending_sort_by_act(items: list[BinItem], bins: list[Bin]):
    items.sort(key=lambda x: x.act, reverse=True)
    return next_best_fit_no_sort(items, bins)


if __name__ == "__main__":
    # items = [
    #     create_item(0, 128, 0, 128) for _ in range(1000)
    # ]  # Generate 100 items

    items = [create_item_by_blocks(randint(1, 128)) for _ in range(1000)]

    bins = [create_bin()]

    ## default
    bins_ff_no_sort = first_fit_no_sort(deepcopy(items), deepcopy(bins))
    bins_ff_asc_kv = first_fit_ascending_sort_by_kv(deepcopy(items), deepcopy(bins))
    bins_ff_desc_kv = first_fit_descending_sort_by_kv(deepcopy(items), deepcopy(bins))
    bins_ff_asc_act = first_fit_ascending_sort_by_act(deepcopy(items), deepcopy(bins))
    bins_ff_desc_act = first_fit_descending_sort_by_act(deepcopy(items), deepcopy(bins))

    bins_bf_no_sort = best_fit_no_sort(deepcopy(items), deepcopy(bins))
    bins_bf_asc_kv = best_fit_ascending_sort_by_kv(deepcopy(items), deepcopy(bins))
    bins_bf_desc_kv = best_fit_descending_sort_by_kv(deepcopy(items), deepcopy(bins))
    bins_bf_asc_act = best_fit_ascending_sort_by_act(deepcopy(items), deepcopy(bins))
    bins_bf_desc_act = best_fit_descending_sort_by_act(deepcopy(items), deepcopy(bins))

    bins_nbf_asc_kv = next_best_fit_ascending_sort_by_kv(
        deepcopy(items), deepcopy(bins)
    )
    bins_nbf_desc_kv = next_best_fit_descending_sort_by_kv(
        deepcopy(items), deepcopy(bins)
    )
    bins_nbf_asc_act = next_best_fit_ascending_sort_by_act(
        deepcopy(items), deepcopy(bins)
    )
    bins_nbf_desc_act = next_best_fit_descending_sort_by_act(
        deepcopy(items), deepcopy(bins)
    )

    results = []
    results.append(get_bin_stat("ff_no_sort", bins_ff_no_sort))
    results.append(get_bin_stat("ff_asc_kv", bins_ff_asc_kv))
    results.append(get_bin_stat("ff_desc_kv", bins_ff_desc_kv))
    results.append(get_bin_stat("ff_asc_act", bins_ff_asc_act))
    results.append(get_bin_stat("ff_desc_act", bins_ff_desc_act))
    results.append(get_bin_stat("bf_no_sort", bins_bf_no_sort))
    results.append(get_bin_stat("bf_asc_kv", bins_bf_asc_kv))
    results.append(get_bin_stat("bf_desc_kv", bins_bf_desc_kv))
    results.append(get_bin_stat("bf_asc_act", bins_bf_asc_act))
    results.append(get_bin_stat("bf_desc_act", bins_bf_desc_act))
    results.append(get_bin_stat("nbf_asc_kv", bins_nbf_asc_kv))
    results.append(get_bin_stat("nbf_desc_kv", bins_nbf_desc_kv))
    results.append(get_bin_stat("nbf_asc_act", bins_nbf_asc_act))
    results.append(get_bin_stat("nbf_desc_act", bins_nbf_desc_act))

    # print(f"Number of bins: {len(bins)}")
    # print(f"mean of bin balance: {mean([bin.get_bin_balance() for bin in bins]):.2f}")

    # print(
    #     f"Geometric mean of bin utilization: {geomean([bin.get_bin_util() for bin in bins]):.2f}"
    # )

    results.sort(key=lambda x: x["mean_bin_balance"])

    for stat in results:
        pprint(stat)
