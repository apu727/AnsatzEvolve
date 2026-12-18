/*
 * Test every public HamiltonianMatrix::apply overload on the second-quantised (on the fly) path
 * against the fully constructed (Eigen sparse) matrix built from the same integrals.
 *
 * The second-quantised path is forced with maxSizeForFullConstruction = 0.
 * The reference is computed directly as dest = src * H using the fully constructed sparse matrix.
 *
 * Coverage:
 *  - compressed (SZ and number compressors) and uncompressed (nullptr compressor)
 *  - N < 8, N not a multiple of 8, N a multiple of 8, and larger 12 qubit (H6, uncompressed) and 16 qubit (H8, compressed) systems
 *  - single vectors (W = 1 real, W = 2 when numType is complex) and matrices with R = 1, 3, 17 rows
 *  - in complex mode also a complex Hamiltonian (HamiltonianMatrix<numType, numType>, scalar path) built from the same
 *    integrals, so its elements are real but stored and applied as complex numbers
 *
 *  Tested overloads:
 *  void apply(const Eigen::Matrix<vectorType,-1,-1,ColMajor>& src, Eigen::Matrix<vectorType,-1,-1,ColMajor>& dest) const;
 *  void apply(const Eigen::Map<const Eigen::Matrix<vectorType,1,-1,RowMajor>,Aligned32>& src, Eigen::Map<...>& dest) const;
 *  void apply(const Eigen::Map<const Eigen::Matrix<vectorType,-1,-1,RowMajor>,Aligned32>& src, Eigen::Map<...>& dest,
 *             const Eigen::SparseMatrix<realNumType,RowMajor>* compress = nullptr) const;
 *  vector<vectorType> apply(const vector<vectorType>& src) const;
 *  vector<vectorType>& apply(const vector<vectorType>& src, vector<vectorType>& dest) const;
 */
#include "TestUtil.hpp"
#include "hamiltonianmatrix.h"
#include "logger.h"
#include "operatorpool.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <random>

#ifdef useComplex
// Same integrals as the H4 test resource, from the complex example
static const std::string H4Path = ANSATZEVOLVE_RESOURCE_DIR "/H4_Complex/L1/H4";
#else
static const std::string H4Path = ANSATZEVOLVE_RESOURCE_DIR "/H4/L1/H4";
#endif
static const std::string H6Path = ANSATZEVOLVE_RESOURCE_DIR "/H6/L1/H6";
static const std::string H8Path = ANSATZEVOLVE_RESOURCE_DIR "/H8/L1/H8";
static constexpr double relTol = 1e-12;

typedef HamiltonianMatrix<realNumType, numType> HamiltonianType;
typedef Eigen::Matrix<numType, -1, -1, Eigen::ColMajor> ColMat;
typedef Eigen::Matrix<numType, -1, -1, Eigen::RowMajor> RowMat;
typedef Eigen::Matrix<numType, 1, -1, Eigen::RowMajor> RowVec;
typedef Eigen::SparseMatrix<numType, Eigen::ColMajor> SparseH;
typedef vector<numType>::EigenVector LinalgEigenVector;

struct applyTestSystem
{
    std::string name;
    std::string path;
    size_t numberOfQubits;
    std::shared_ptr<compressor> comp;
};

template<typename T>
static T randomNumberT(std::mt19937_64 &gen)
{
    std::uniform_real_distribution<realNumType> dist(-1, 1);
    if constexpr (std::is_same_v<T, realNumType>)
        return dist(gen);
    else
    {
        realNumType re = dist(gen);
        realNumType im = dist(gen);
        return T(re, im);
    }
}
static numType randomNumber(std::mt19937_64 &gen)
{
    return randomNumberT<numType>(gen);
}

static RowMat randomMatrix(std::mt19937_64 &gen, long rows, long cols)
{
    RowMat m(rows, cols);
    for (long i = 0; i < rows; i++)
        for (long j = 0; j < cols; j++)
            m(i, j) = randomNumber(gen);
    return m;
}

// max|found - expected| relative to max|expected|, non finite values in found fail
template<typename A, typename B>
static int expectClose(const A &expected, const B &found, const std::string &message)
{
    if (expectEqual(expected.rows(), found.rows(), "HamiltonianApplyTests", message + " rows")) return 1;
    if (expectEqual(expected.cols(), found.cols(), "HamiltonianApplyTests", message + " cols")) return 1;
    const realNumType scale = std::max<realNumType>(expected.cwiseAbs().maxCoeff(), 1e-300);
    realNumType relativeError = std::numeric_limits<realNumType>::infinity();
    if (found.allFinite()) relativeError = (expected - found).cwiseAbs().maxCoeff() / scale;
    return expectNear(0.0, relativeError, relTol, "HamiltonianApplyTests", message);
}

// Runs every overload of H on random input and compares with the reference src * S
template<typename HType>
static int testAllOverloads(const HType &H, const SparseH &S, const std::shared_ptr<compressor> &comp, std::mt19937_64 &gen, const std::string &label)
{
    int ret = 0;
    const long N = S.rows();
    const numType nan = std::numeric_limits<realNumType>::quiet_NaN();

    // Single vectors
    {
        RowVec src = randomMatrix(gen, 1, N);
        RowVec ref = src * S;

        // Map overload, dest pre-filled with NaN to check it is overwritten
        RowVec destStorage = RowVec::Constant(1, N, nan);
        Eigen::Map<const RowVec, Eigen::Aligned32> srcMap(src.data(), 1, N);
        Eigen::Map<RowVec, Eigen::Aligned32> destMap(destStorage.data(), 1, N);
        H.apply(srcMap, destMap);
        ret += expectClose(ref, destStorage, label + " apply(Map 1xN)");

        vector<numType> srcVec(src.transpose(), comp);
        vector<numType> destVec(LinalgEigenVector::Constant(N, nan), comp);
        H.apply(srcVec, destVec);
        const LinalgEigenVector destEigen = destVec;
        ret += expectClose(ref, destEigen.transpose(), label + " apply(vector, vector&)");

        vector<numType> retVec = H.apply(srcVec);
        const LinalgEigenVector retEigen = retVec;
        ret += expectClose(ref, retEigen.transpose(), label + " apply(vector)");
    }

    // Matrices, rows = vectors
    for (long R : {1l, 3l, 17l})
    {
        std::string rLabel = label + " R=" + std::to_string(R);
        RowMat src = randomMatrix(gen, R, N);
        RowMat ref = src * S;

        ColMat srcC = src;
        ColMat destC = ColMat::Constant(2, 5, nan); // wrong shape on purpose, apply resizes
        H.apply(srcC, destC);
        ret += expectClose(ref, destC, rLabel + " apply(ColMajor)");

        RowMat destR = RowMat::Constant(R, N, nan);
        Eigen::Map<const RowMat, Eigen::Aligned32> srcMap(src.data(), R, N);
        Eigen::Map<RowMat, Eigen::Aligned32> destMap(destR.data(), R, N);
        H.apply(srcMap, destMap);
        ret += expectClose(ref, destR, rLabel + " apply(RowMajor Map)");

        // With the optional left compression matrix: dest = (compress * src) * H
        const long RC = R + 2;
        std::vector<Eigen::Triplet<realNumType>> trips;
        std::uniform_real_distribution<realNumType> dist(-1, 1);
        for (long i = 0; i < RC; i++)
            for (long k = 0; k < R; k++)
                if ((i + 2 * k) % 3 != 0) trips.emplace_back(i, k, dist(gen));
        Eigen::SparseMatrix<realNumType, Eigen::RowMajor> compress(RC, R);
        compress.setFromTriplets(trips.begin(), trips.end());
        RowMat refC = (compress.cast<numType>() * src) * S;
        RowMat destRC = RowMat::Constant(RC, N, nan);
        Eigen::Map<RowMat, Eigen::Aligned32> destMapC(destRC.data(), RC, N);
        H.apply(srcMap, destMapC, &compress);
        ret += expectClose(refC, destRC, rLabel + " apply(RowMajor Map, compress)");
    }
    return ret;
}

template<typename HType>
static int testSystem(const applyTestSystem &sys, std::mt19937_64 &gen)
{
    int ret = 0;
    auto t0 = std::chrono::steady_clock::now();
    HType Hfull(sys.path, sys.numberOfQubits, sys.comp);
    HType Hsq(sys.path, sys.numberOfQubits, sys.comp, 0);
    if (!Hfull.ok() || !Hsq.ok() || !Hfull.canGetSparse() || Hsq.canGetSparse())
    {
        logger().printf(
            "Test failed in \"HamiltonianApplyTests\" with message: %s did not construct as expected (full ok %d sparse %d, secQuant "
            "ok %d sparse %d)\n",
            sys.name.c_str(), Hfull.ok(), Hfull.canGetSparse(), Hsq.ok(), Hsq.canGetSparse()
        );
        return 1;
    }
    SparseH S = Hfull.getSparse().template cast<numType>();
    if (expectEqual((long) Hsq.rows(), S.rows(), "HamiltonianApplyTests", sys.name + " reference rows")) return 1;
    if (expectEqual((long) Hsq.cols(), S.cols(), "HamiltonianApplyTests", sys.name + " reference cols")) return 1;
    logger().log(sys.name + " N", (size_t) S.rows());

    // The reference must not be trivial
    ret += expectNear(0l, S.nonZeros(), NotComparison(std::equal_to<>()), "HamiltonianApplyTests", sys.name + " reference has no nonzeros");

    ret += testAllOverloads(Hfull, S, sys.comp, gen, sys.name + " full");
    ret += testAllOverloads(Hsq, S, sys.comp, gen, sys.name + " secQuant");
    auto t1 = std::chrono::steady_clock::now();
    logger().log(sys.name + " time (ms)", (double) std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    return ret;
}

int HamiltonianApplyTests(int argc, char **argv)
{
    int ret = 0;
    std::mt19937_64 gen(20251216);

    std::vector<applyTestSystem> systems = {
        {"H4 SZ(1,0) N=4", H4Path, 8, std::make_shared<SZAndnumberOperatorCompressor>(1 << 8, 1, 0)},
        {"H4 SZ(2,2) N=36", H4Path, 8, std::make_shared<SZAndnumberOperatorCompressor>(1 << 8, 2, 2)},
        {"H4 SZ(2,1) N=24", H4Path, 8, std::make_shared<SZAndnumberOperatorCompressor>(1 << 8, 2, 1)},
        {"H4 number(4) N=70", H4Path, 8, std::make_shared<numberOperatorCompressor>(4, 1 << 8)},
        {"H4 uncompressed N=256", H4Path, 8, nullptr},
        {"H8 SZ(4,4) N=4900", H8Path, 16, std::make_shared<SZAndnumberOperatorCompressor>(1 << 16, 4, 4)},
        {"H6 uncompressed N=4096", H6Path, 12, nullptr},
    };
    for (auto &sys : systems)
        ret += testSystem<HamiltonianType>(sys, gen);
#ifdef useComplex
    for (auto &sys : systems)
    {
        applyTestSystem complexSys = sys;
        complexSys.name = "complex H " + sys.name;
        ret += testSystem<HamiltonianMatrix<numType, numType>>(complexSys, gen);
    }
#endif
    return ret > 0 ? -1 : 0;
}
