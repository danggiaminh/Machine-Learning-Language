/*
 * common/affinity.c: đếm lõi vật lý theo topology sysfs và CPU affinity của tiến
 * trình cho ngân sách luồng. Nguyên mẫu ở ref/matmul.h (tên mll_matmul_avx2_* giữ
 * nguyên, không dùng lệnh AVX2 nào).
 *
 * File nằm ngoài csrc/fast/ nên biên dịch bằng cflags.txt (không -mavx2): các hàm
 * này được gọi trên đường init_parallel của cả hai làn, kể cả làn ref
 * (Rust: dispatch::affinity_physical_cores).
 */
/* _GNU_SOURCE cho cpu_set_t/sched_getaffinity (glibc ẩn các khai báo này dưới
 * -std=c11 thuần). */
#define _GNU_SOURCE 1
#include "ref/matmul.h"

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/*
 * Đọc (physical_package_id, core_id) của cpu qua topology sysfs như hàm đếm lõi
 * toàn máy ở dưới đã làm: thiếu file hoặc đọc lỗi thì trả 0 và KHÔNG đoán,
 * khớp hành vi cũ (CPU đó bị bỏ qua). Dùng chung bởi cả hai hàm đếm lõi; helper
 * static, thuần đọc, không ghi toàn cục.
 */
static int fa_cpu_topology(long cpu, int *pkg_out, int *core_out) {
    char path[160];
    int pkg = 0;
    int core = 0;
    FILE *f;

    snprintf(path, sizeof path,
             "/sys/devices/system/cpu/cpu%ld/topology/physical_package_id", cpu);
    f = fopen(path, "r");
    if (f == NULL || fscanf(f, "%d", &pkg) != 1) {
        if (f != NULL) {
            fclose(f);
        }
        return 0;
    }
    fclose(f);
    snprintf(path, sizeof path,
             "/sys/devices/system/cpu/cpu%ld/topology/core_id", cpu);
    f = fopen(path, "r");
    if (f == NULL || fscanf(f, "%d", &core) != 1) {
        if (f != NULL) {
            fclose(f);
        }
        return 0;
    }
    fclose(f);
    *pkg_out = pkg;
    *core_out = core;
    return 1;
}

/*
 * GỢI Ý số lõi VẬT LÝ cho tầng trên lúc khởi tạo: đếm cặp (physical_package_id,
 * core_id) phân biệt trong /sys/devices/system/cpu/cpuN/topology của các cpu liệt
 * kê được — hai luồng SMT của cùng lõi dùng chung core_id nên chỉ đếm một. Đây là
 * đọc topology thật, không suy đoán theo số luồng online. Khi không liệt kê/đọc
 * được topology (sysfs thiếu, quyền, máy không phải Linux như vậy), dự phòng về
 * sysconf(_SC_NPROCESSORS_ONLN): số này đếm cả SMT nên có thể lớn hơn số lõi vật
 * lý và KHÔNG bảo đảm không oversubscribe khi truyền thẳng vào executor_init. Hàm
 * thuần đọc, không ghi toàn cục; muốn áp dụng phải truyền kết quả vào
 * mll_matmul_avx2_executor_init.
 *
 * Lưu ý: hàm này đếm TOÀN MÁY, không xét CPU affinity của tiến trình; muốn tôn
 * trọng affinity (ví dụ taskset xuống 1 CPU vẫn chỉ cần 1 luồng) thì dùng
 * mll_matmul_avx2_affinity_cores ở dưới với buffer mask do caller cấp.
 */
MLL_API int mll_matmul_avx2_physical_cores(void) {
    enum { FA_MAX_CPUS = 1024 };
    int pkgs[FA_MAX_CPUS];
    int cores[FA_MAX_CPUS];
    int count = 0;
    DIR *dir = opendir("/sys/devices/system/cpu");
    const long onln = sysconf(_SC_NPROCESSORS_ONLN);

    if (dir != NULL) {
        struct dirent *ent;

        while ((ent = readdir(dir)) != NULL) {
            char *end = NULL;
            long cpu;
            int pkg = 0;
            int core = 0;
            int found = 0;
            int i;

            if (strncmp(ent->d_name, "cpu", 3) != 0) {
                continue;
            }
            cpu = strtol(ent->d_name + 3, &end, 10);
            if (cpu < 0 || end == ent->d_name + 3 || *end != '\0') {
                continue;
            }
            if (!fa_cpu_topology(cpu, &pkg, &core)) {
                continue; /* như cũ: CPU thiếu topology thì bỏ qua, không đoán */
            }
            for (i = 0; i < count; ++i) {
                if (pkgs[i] == pkg && cores[i] == core) {
                    found = 1;
                    break;
                }
            }
            if (!found && count < FA_MAX_CPUS) {
                pkgs[count] = pkg;
                cores[count] = core;
                ++count;
            }
        }
        closedir(dir);
    }
    if (count > 0) {
        return count;
    }
    return onln > 0 ? (int)onln : 1;
}

/* Bit cpu trong mask do caller cấp: kernel xếp mask theo từ tăng dần; trên
 * glibc x86_64 mỗi từ là unsigned long. Đọc trực tiếp trên vùng nhớ do caller
 * cấp sau khi sched_getaffinity điền đủ mask_bytes byte. Hàm này KHÔNG tự
 * kiểm biên theo kích thước buffer (không nhận kích thước) nên caller phải
 * chốt mọi cpu đưa vào trong [0, mask_bytes*8) trước khi gọi — xem chốt ncpu
 * trong mll_matmul_avx2_affinity_cores. */
static int fa_mask_has(const cpu_set_t *set, int cpu) {
    enum { FA_BITS_PER_WORD = (int)(sizeof(unsigned long) * 8) };
    const unsigned long *words = (const unsigned long *)set;

    return (int)((words[cpu / FA_BITS_PER_WORD] >> (cpu % FA_BITS_PER_WORD)) & 1UL);
}

/* Số bit set trong đúng mask_bytes byte đầu của set, đếm theo từng từ
 * unsigned long bằng __builtin_popcountl. Chỉ đọc trong mask_bytes, không
 * đọc quá buffer caller cấp (thay cho đếm bit động cần kích thước set mà
 * hàm này không dùng). */
static int fa_mask_count(const cpu_set_t *set, size_t mask_bytes) {
    const unsigned long *words = (const unsigned long *)set;
    const size_t nwords = mask_bytes / sizeof(unsigned long);
    size_t i;
    int count = 0;

    for (i = 0; i < nwords; ++i) {
        count += __builtin_popcountl(words[i]);
    }
    return count;
}

/* Số CPU cấu hình (sysconf _SC_NPROCESSORS_CONF) đáng tin, hoặc 1024 khi
 * sysconf không cho giá trị dùng được; dùng chung bởi accessor kích thước
 * buffer bên dưới. */
static long fa_nprocessors_conf(void) {
    const long nconf = sysconf(_SC_NPROCESSORS_CONF);

    return nconf > 0 ? nconf : 1024;
}

/* Kích thước byte của buffer mask đủ cho số CPU cấu hình thật:
 * ceil(ncpu / bits-per-word) từ, với ncpu = sysconf(_SC_NPROCESSORS_CONF)
 * đáng tin của fa_nprocessors_conf (1024 khi sysconf không dùng được).
 * Đây là kích thước tối thiểu caller nên cấp cho
 * mll_matmul_avx2_affinity_cores; hàm thuần đọc, không ghi toàn cục. */
MLL_API size_t mll_matmul_avx2_affinity_mask_bytes(void) {
    enum { FA_BITS_PER_WORD = (int)(sizeof(unsigned long) * 8) };
    const unsigned long nwords =
        (unsigned long)((fa_nprocessors_conf() + (long)FA_BITS_PER_WORD - 1) /
                        (long)FA_BITS_PER_WORD);

    return (size_t)nwords * sizeof(unsigned long);
}

/*
 * Số lõi VẬT LÝ phân biệt GIAO với tập CPU trong affinity mask HIỆN TẠI của tiến
 * trình: đếm cặp (physical_package_id, core_id) phân biệt chỉ trên các CPU
 * thuộc affinity hiện tại — hai luồng SMT của cùng lõi dùng chung core_id nên
 * chỉ đếm một, và hai CPU khác lõi vật lý cho 2. Đây là hàm ưu tiên cho ngân
 * sách luồng khi tiến trình bị taskset/cgroup giới hạn CPU: executor tôn trọng
 * affinity trước mọi phép đo tiếp theo. Hàm thuần đọc, không ghi toàn cục.
 *
 * Buffer mask do CALLER cấp: mask phải ghi được, căn theo
 * alignof(unsigned long), và mask_bytes phải là bội của
 * sizeof(unsigned long); hàm ghi affinity đọc được vào đúng mask_bytes byte
 * đầu. Kích thước khuyến nghị lấy từ mll_matmul_avx2_affinity_mask_bytes().
 * Hàm không tự lấy thêm vùng nhớ nào: mọi vòng đọc bit đều bị chốt trong
 * mask_bytes (xem chốt ncpu trong thân hàm).
 *
 * Giá trị trả: >= 1 khi đọc được affinity (mọi đường cũ đều >= 1); duy nhất
 * -1 nghĩa là buffer không dùng được (mask NULL, mask_bytes nhỏ hơn một từ,
 * hoặc kernel từ chối buffer vì ngắn hơn kernel cần khi đọc affinity) để
 * caller phóng buffer rồi gọi lại. Lỗi đọc affinity khác vẫn rơi về
 * mll_matmul_avx2_physical_cores() toàn máy như cũ.
 *
 * Đếm: mỗi CPU thuộc affinity có topology đọc được chỉ tính là lõi mới khi
 * không có CPU-trước-nó-nào thuộc affinity có topology đọc được và dùng chung
 * (package, core). CPU thiếu file topology thì bỏ qua như hàm cũ, không đoán.
 *
 * Đọc topology mỗi CPU một lần: topology của mỗi CPU thuộc
 * affinity có chỉ số < FA_MAX_CPUS (1024, cùng cận của hàm toàn máy ở trên)
 * được đọc từ sysfs đúng một lần, ở lượt của chính CPU đó, vào bảng cục bộ
 * trên ngăn xếp (pkgs, cores, known: 9 KiB; không cấp phát động, không VLA, không
 * biến toàn cục hay static), và phép so trùng với các CPU trước nó làm trong
 * bộ nhớ. CPU có chỉ số >= FA_MAX_CPUS không vào bảng: khi là CPU trước của
 * một CPU khác, topology của nó được đọc lại trực tiếp như bản cũ, nên vẫn
 * không có giới hạn số lõi. Cùng thứ tự duyệt, cùng logic seen, cùng nhánh
 * fallback với bản cũ, nên giá trị trả giống hệt với mọi mask khi topology
 * sysfs không đổi trong lúc gọi. Với n CPU (< FA_MAX_CPUS) thuộc affinity,
 * lõi phân biệt, số lần fopen giảm từ n(n+1) xuống 2n.
 *
 * Fallback:
 * - mask NULL hoặc mask_bytes < sizeof(unsigned long): trả -1 ngay, không
 *   gọi sched_getaffinity.
 * - sched_getaffinity lỗi EINVAL (buffer ngắn hơn kernel cần): trả -1 để
 *   caller phóng buffer. Lỗi đọc khác: trả
 *   mll_matmul_avx2_physical_cores() (toàn máy, như cũ).
 * - Đọc affinity thành công nhưng đếm được 0 lõi (mọi CPU trong affinity đều
 *   thiếu file topology): trả số bit set trong mask theo fa_mask_count.
 *   Số này vẫn có thể oversubscribe theo SMT nhưng đúng phạm vi affinity
 *   thật; kernel cấm trả mask rỗng khi gọi thành công nên số bit luôn >= 1
 *   ở nhánh này.
 */
MLL_API int mll_matmul_avx2_affinity_cores(void *mask, size_t mask_bytes) {
    /* Cận của bảng topology cục bộ: cùng giá trị FA_MAX_CPUS của
     * mll_matmul_avx2_physical_cores. known[i] = 1 đúng khi CPU i thuộc
     * affinity và topology của nó đọc được; khi đó pkgs[i], cores[i] là giá
     * trị đã đọc. 2 x 4 KiB + 1 KiB trên ngăn xếp. */
    enum { FA_MAX_CPUS = 1024 };
    int pkgs[FA_MAX_CPUS];
    int cores[FA_MAX_CPUS];
    unsigned char known[FA_MAX_CPUS];
    cpu_set_t *set;
    int ncpu;
    int count = 0;
    int cpu;

    if (mask == NULL || mask_bytes < sizeof(unsigned long)) {
        return -1; /* buffer không dùng được: không gọi affinity */
    }
    set = (cpu_set_t *)mask;
    /* Chốt ncpu TRƯỚC mọi vòng đọc bit: fa_mask_has không tự kiểm biên theo
     * kích thước buffer nên ncpu phải bị chặn bằng cả số CPU cấu hình đáng
     * tin lẫn số bit vừa trong mask_bytes. Đây là chốt duy nhất bịt đường
     * đọc tràn khi buffer caller ngắn hơn số CPU cấu hình. */
    {
        const long nconf = fa_nprocessors_conf();
        const size_t bits = mask_bytes * 8u;
        const long by_bits = bits > (size_t)LONG_MAX ? LONG_MAX : (long)bits;
        const long n = nconf < by_bits ? nconf : by_bits;

        ncpu = n > (long)INT_MAX ? INT_MAX : (int)n;
    }
    memset(set, 0, mask_bytes);
    if (sched_getaffinity(0, mask_bytes, set) != 0) {
        if (errno == EINVAL) {
            return -1; /* buffer ngắn hơn kernel cần: caller phóng rồi gọi lại */
        }
        return mll_matmul_avx2_physical_cores(); /* fallback: affinity đọc lỗi */
    }
    /* Điền 0 cả ba bảng: không ô nào được đọc khi chưa ghi (known = 0 cho CPU
     * ngoài affinity hoặc thiếu topology). */
    memset(known, 0, sizeof known);
    memset(pkgs, 0, sizeof pkgs);
    memset(cores, 0, sizeof cores);
    for (cpu = 0; cpu < ncpu; ++cpu) {
        int pkg = 0;
        int core = 0;
        int seen = 0;
        int prev;

        if (!fa_mask_has(set, cpu)) {
            continue;
        }
        if (!fa_cpu_topology(cpu, &pkg, &core)) {
            continue; /* như cũ: CPU thiếu topology thì bỏ qua, không đoán; known giữ 0 */
        }
        if (cpu < FA_MAX_CPUS) {
            pkgs[cpu] = pkg;
            cores[cpu] = core;
            known[cpu] = 1;
        }
        for (prev = 0; prev < cpu; ++prev) {
            int ppkg = 0;
            int pcore = 0;

            if (!fa_mask_has(set, prev)) {
                continue;
            }
            if (prev < FA_MAX_CPUS) {
                /* prev < cpu < ncpu nên lượt cpu == prev đã chạy với cùng mask:
                 * known[prev] = 1 đúng khi topology của prev đọc được, như lời
                 * gọi đọc lại của bản cũ. */
                if (known[prev] && pkgs[prev] == pkg && cores[prev] == core) {
                    seen = 1;
                    break;
                }
            } else if (fa_cpu_topology(prev, &ppkg, &pcore) && ppkg == pkg &&
                       pcore == core) {
                seen = 1; /* prev ngoài bảng: đọc trực tiếp như bản cũ */
                break;
            }
        }
        if (!seen) {
            ++count;
        }
    }
    if (count == 0) {
        /* Affinity đọc được nhưng không CPU nào có topology: trả số bit set
         * trong mask (>= 1, kernel cấm mask rỗng khi gọi thành công). */
        count = fa_mask_count(set, mask_bytes);
    }
    return count > 0 ? count : 1;
}
