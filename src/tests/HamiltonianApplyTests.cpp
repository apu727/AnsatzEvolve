// Every HamiltonianMatrix::apply overload on the second quantised path (maxSizeForFullConstruction = 0) against the stored
// sparse matrix built from the same integrals. Compressed and uncompressed, N below, not a multiple of and a multiple of 8,
// single vectors and 1, 3, 17 vectors at once. In complex mode also a complex Hamiltonian (scalar path).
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

struct ApplyTestSystem
{
    std::string name;
    std::string path;
    size_t numberOfQubits;
    std::shared_ptr<compressor> comp;
};

template<typename T = numType>
static T randomNumber(std::mt19937_64 &gen)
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
static RowMat randomMatrix(std::mt19937_64 &gen, long rows, long cols)
{
    RowMat m(rows, cols);
    for (long i = 0; i < rows; i++)
        for (long j = 0; j < cols; j++)
            m(i, j) = randomNumber(gen);
    return m;
}

// max|expected - found| relative to max|expected|. Infinite for a shape mismatch or non finite values in found
template<typename A, typename B>
static realNumType relativeMaxDifference(const A &expected, const B &found)
{
    if (expected.rows() != found.rows() || expected.cols() != found.cols()) return std::numeric_limits<realNumType>::infinity();
    if (!found.allFinite()) return std::numeric_limits<realNumType>::infinity();
    const realNumType scale = std::max<realNumType>(expected.cwiseAbs().maxCoeff(), 1e-300);
    return (expected - found).cwiseAbs().maxCoeff() / scale;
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
        ret += expectNear(0.0, relativeMaxDifference(ref, destStorage), relTol, __PRETTY_FUNCTION__, label + " apply(Map 1xN)");

        vector<numType> srcVec(src.transpose(), comp);
        vector<numType> destVec(LinalgEigenVector::Constant(N, nan), comp);
        H.apply(srcVec, destVec);
        const LinalgEigenVector destEigen = destVec;
        ret += expectNear(0.0, relativeMaxDifference(ref, destEigen.transpose()), relTol, __PRETTY_FUNCTION__, label + " apply(vector, vector&)");

        vector<numType> retVec = H.apply(srcVec);
        const LinalgEigenVector retEigen = retVec;
        ret += expectNear(0.0, relativeMaxDifference(ref, retEigen.transpose()), relTol, __PRETTY_FUNCTION__, label + " apply(vector)");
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
        ret += expectNear(0.0, relativeMaxDifference(ref, destC), relTol, __PRETTY_FUNCTION__, rLabel + " apply(ColMajor)");

        RowMat destR = RowMat::Constant(R, N, nan);
        Eigen::Map<const RowMat, Eigen::Aligned32> srcMap(src.data(), R, N);
        Eigen::Map<RowMat, Eigen::Aligned32> destMap(destR.data(), R, N);
        H.apply(srcMap, destMap);
        ret += expectNear(0.0, relativeMaxDifference(ref, destR), relTol, __PRETTY_FUNCTION__, rLabel + " apply(RowMajor Map)");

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
        ret += expectNear(0.0, relativeMaxDifference(refC, destRC), relTol, __PRETTY_FUNCTION__, rLabel + " apply(RowMajor Map, compress)");
    }
    return ret;
}

template<typename HType>
static int testSystem(const ApplyTestSystem &sys, std::mt19937_64 &gen)
{
    int ret = 0;
    auto t0 = std::chrono::steady_clock::now();
    HType Hfull(sys.path, sys.numberOfQubits, sys.comp);
    HType Hsq(sys.path, sys.numberOfQubits, sys.comp, 0);
    if (expectEqual(true, Hfull.ok() && Hfull.canGetSparse(), __PRETTY_FUNCTION__, sys.name + " full did not construct")) return 1;
    if (expectEqual(true, Hsq.ok() && !Hsq.canGetSparse(), __PRETTY_FUNCTION__, sys.name + " secQuant did not construct")) return 1;
    SparseH S = Hfull.getSparse().template cast<numType>();
    if (expectEqual(Hsq.rows(), S.rows(), __PRETTY_FUNCTION__, sys.name + " reference rows")) return 1;
    if (expectEqual(Hsq.cols(), S.cols(), __PRETTY_FUNCTION__, sys.name + " reference cols")) return 1;
    logger().log(sys.name + " N", (size_t) S.rows());

    // The reference must not be trivial
    ret += expectNear(0l, S.nonZeros(), NotComparison(std::equal_to<>()), __PRETTY_FUNCTION__, sys.name + " reference has no nonzeros");

    ret += testAllOverloads(Hfull, S, sys.comp, gen, sys.name + " full");
    ret += testAllOverloads(Hsq, S, sys.comp, gen, sys.name + " secQuant");
    if constexpr (logTimings)
    {
        auto t1 = std::chrono::steady_clock::now();
        logger().log(sys.name + " time (ms)", (double) std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
    }
    return ret;
}

int HamiltonianApplyTests(int argc, char **argv)
{
    int ret = 0;
    std::mt19937_64 gen(20251216);

    std::vector<ApplyTestSystem> systems = {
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
        ApplyTestSystem complexSys = sys;
        complexSys.name = "complex H " + sys.name;
        ret += testSystem<HamiltonianMatrix<numType, numType>>(complexSys, gen);
    }
#endif
    return ret > 0 ? -1 : 0;
}
