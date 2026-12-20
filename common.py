from sklearn.model_selection import train_test_split
import numpy as np


GLOBAL_SEED = 42

def build_word_dataframe(df, pics_path):
	df_selected = df[["word_id", "word_text", "user_class"]].copy()
	df_selected = df_selected.explode(["word_id", "word_text"], ignore_index=True)
	df_selected["word_path"] = pics_path + "/" + df_selected["word_id"].astype(str) + ".png"
	return df_selected

def get_subsets(df, test_size=0.2, val_size=0.20, random_state=GLOBAL_SEED):
    if test_size + val_size >= 1.0:
        raise ValueError("test_size + val_size must be less than 1.0")
    
    relative_val_size = val_size / (1 - test_size)

    # Zbiór treningowy + walidacyjny
    df_train_val, df_test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['user_class']
    )
    
    # Podziel zbiór treningowo-walidacyjny na treningowy (75%) i walidacyjny (25%)
    if (val_size > 0):
        df_train, df_val = train_test_split(
            df_train_val, test_size=relative_val_size, random_state=random_state, stratify=df_train_val['user_class']
        )
    
        return df_train, df_val, df_test
    else:
        return df_train_val, df_test

def get_balanced_disjoint_subsets(df, test_size=0.2, val_size=0.2, random_state=GLOBAL_SEED, verbose=False):
    """
    Dzieli zbiór tak, aby klasy były w 100% rozłączne,
    a proporcje liczby próbek i klas w train/val/test były zbliżone do zadanych.
    """
    if test_size + val_size >= 1.0:
        raise ValueError("test_size + val_size must be less than 1.0")
    if test_size < 0 or val_size < 0:
        raise ValueError("test_size and val_size must be non-negative")

    train_size = 1.0 - test_size - val_size
    total_samples = len(df)

    split_sizes = {
        'train': train_size,
        'val': val_size,
        'test': test_size
    }

    # 1. Zlicz próbki dla każdego autora i przetasuj (dla powtarzalności)
    class_counts = df['user_class'].value_counts()
    total_classes = len(class_counts)
    target_sample_counts = {
        split: total_samples * size for split, size in split_sizes.items()
    }
    target_class_counts = {
        split: total_classes * size for split, size in split_sizes.items()
    }
    active_splits = [split for split, size in split_sizes.items() if size > 0]
    
    # Tasowanie autorów o tej samej liczbie próbek (reproducibility)
    rng = np.random.default_rng(random_state)
    shuffled_classes = rng.permutation(class_counts.index)
    sorted_classes = sorted(shuffled_classes, key=lambda c: class_counts[c], reverse=True)

    assigned_classes = {'train': [], 'val': [], 'test': []}
    current_sample_counts = {'train': 0, 'val': 0, 'test': 0}

    def split_error(split, sample_count, class_count):
        return (
            ((sample_count - target_sample_counts[split]) / total_samples) ** 2
            + ((class_count - target_class_counts[split]) / total_classes) ** 2
        )

    # 2. Przydzielaj każdą klasę tak, by minimalizować łączne odchylenie
    # proporcji próbek i klas od wartości docelowych.
    for cls in sorted_classes:
        count = class_counts[cls]

        best_split = min(
            active_splits,
            key=lambda candidate_split: sum(
                split_error(
                    split,
                    current_sample_counts[split] + (count if split == candidate_split else 0),
                    len(assigned_classes[split]) + (1 if split == candidate_split else 0),
                )
                for split in active_splits
            ),
        )
        assigned_classes[best_split].append(cls)
        current_sample_counts[best_split] += count

    # Popraw przydział, przenosząc klasy lub zamieniając je między podzbiorami.
    while True:
        changed = False

        while True:
            best_delta = 0
            best_move = None
            current_errors = {
                split: split_error(
                    split, current_sample_counts[split], len(assigned_classes[split])
                )
                for split in active_splits
            }

            for source in active_splits:
                if len(assigned_classes[source]) <= 1:
                    continue
                for cls in assigned_classes[source]:
                    count = class_counts[cls]
                    for destination in active_splits:
                        if destination == source:
                            continue
                        delta = (
                            split_error(
                                source,
                                current_sample_counts[source] - count,
                                len(assigned_classes[source]) - 1,
                            )
                            + split_error(
                                destination,
                                current_sample_counts[destination] + count,
                                len(assigned_classes[destination]) + 1,
                            )
                            - current_errors[source]
                            - current_errors[destination]
                        )
                        if delta < best_delta - 1e-12:
                            best_delta = delta
                            best_move = (source, destination, cls)

            if best_move is None:
                break

            source, destination, cls = best_move
            count = class_counts[cls]
            assigned_classes[source].remove(cls)
            assigned_classes[destination].append(cls)
            current_sample_counts[source] -= count
            current_sample_counts[destination] += count
            changed = True

        # Zamiana klas nie zmienia ich liczby w podzbiorach, poprawia tylko próbki.
        while True:
            best_delta = 0
            best_swap = None
            current_sample_errors = {
                split: (
                    (current_sample_counts[split] - target_sample_counts[split])
                    / total_samples
                ) ** 2
                for split in active_splits
            }

            for index, source in enumerate(active_splits):
                for destination in active_splits[index + 1:]:
                    for source_class in assigned_classes[source]:
                        source_count = class_counts[source_class]
                        for destination_class in assigned_classes[destination]:
                            destination_count = class_counts[destination_class]
                            delta = (
                                (
                                    (
                                        current_sample_counts[source]
                                        - source_count
                                        + destination_count
                                        - target_sample_counts[source]
                                    )
                                    / total_samples
                                ) ** 2
                                + (
                                    (
                                        current_sample_counts[destination]
                                        - destination_count
                                        + source_count
                                        - target_sample_counts[destination]
                                    )
                                    / total_samples
                                ) ** 2
                                - current_sample_errors[source]
                                - current_sample_errors[destination]
                            )
                            if delta < best_delta - 1e-12:
                                best_delta = delta
                                best_swap = (
                                    source, destination, source_class, destination_class
                                )

            if best_swap is None:
                break

            source, destination, source_class, destination_class = best_swap
            source_count = class_counts[source_class]
            destination_count = class_counts[destination_class]
            assigned_classes[source].remove(source_class)
            assigned_classes[destination].remove(destination_class)
            assigned_classes[source].append(destination_class)
            assigned_classes[destination].append(source_class)
            current_sample_counts[source] += destination_count - source_count
            current_sample_counts[destination] += source_count - destination_count
            changed = True

        if not changed:
            break

    # 3. Przefiltruj DataFrame
    df_train = df[df['user_class'].isin(assigned_classes['train'])].copy().reset_index(drop=True)
    df_val = df[df['user_class'].isin(assigned_classes['val'])].copy().reset_index(drop=True)
    df_test = df[df['user_class'].isin(assigned_classes['test'])].copy().reset_index(drop=True)

    # Raport z podziału
    if (verbose):
        print("--- Podział próbek i klas ---")
        print(
            f"Train: {len(df_train)} próbek ({len(df_train)/total_samples*100:.1f}%) | "
            f"{len(assigned_classes['train'])} klas ({len(assigned_classes['train'])/total_classes*100:.1f}%)"
        )
        print(
            f"Val:   {len(df_val)} próbek ({len(df_val)/total_samples*100:.1f}%) | "
            f"{len(assigned_classes['val'])} klas ({len(assigned_classes['val'])/total_classes*100:.1f}%)"
        )
        print(
            f"Test:  {len(df_test)} próbek ({len(df_test)/total_samples*100:.1f}%) | "
            f"{len(assigned_classes['test'])} klas ({len(assigned_classes['test'])/total_classes*100:.1f}%)"
        )

    return df_train, df_val, df_test