// OMPL's FLASK on Panda problems: RRTConnect in ompl::base::FlatStateSpace (order 2) with batched VAMP
// collision checks, set up as in OMPL's demos/flat/FlatManipulatorPlanning.cpp.
//
//   ompl_flask PROBLEMS RESULTS
//
// PROBLEMS and RESULTS are whitespace-separated numbers, written and read by ../benchmark_flask_ompl.py:
//   PROBLEMS: rho range seconds samples_per_rad limit_acceleration simplify seed
//             lower[7] upper[7] max_velocity[7] max_acceleration[7] count, then for each problem
//             start[7] goal[7], spheres n + n*[x y z r], capsules n + n*[p1 p2 r],
//             boxes n + n*[center axis1 axis2 axis3 half_lengths]
//   RESULTS:  a line per problem: status setup_s plan_s simplify_s knots, then for each knot q[7] qd[7] t
// status: 1 solved, 0 out of time, -1 the start or goal is invalid for OMPL. range 0 is OMPL's default.

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#include <ompl/base/ScopedState.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/objectives/FlatEffortObjective.h>
#include <ompl/base/spaces/flat/FlatStateSpace.h>
#include <ompl/base/spaces/flat/FlatTrajectory.h>
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/geometric/planners/rrt/RRTConnect.h>
#include <ompl/util/Console.h>
#include <ompl/util/RandomNumbers.h>
#include <ompl/vamp/FlatVampMotionValidator.h>
#include <ompl/vamp/VampStateSpace.h>
#include <ompl/vamp/VampStateValidityChecker.h>

#include <vamp/collision/factory.hh>
#include <vamp/robots/panda.hh>

namespace ob = ompl::base;
namespace og = ompl::geometric;
using Robot = vamp::robots::Panda;
using Environment = vamp::collision::Environment<vamp::FloatVector<vamp::FloatVectorWidth>>;
using Clock = std::chrono::steady_clock;
constexpr unsigned DIM = Robot::dimension;
using Joints = std::array<double, DIM>;

namespace
{
    // OMPL bounds the derivatives a state holds (at order 2: the velocity). An edge's acceleration is linear
    // in time, so checking it at both ends is exact.
    class AccelerationLimited : public ompl::vamp::FlatVampMotionValidator<Robot>
    {
    public:
        AccelerationLimited(const ob::SpaceInformationPtr &si, const Environment &env, const Joints &limit)
          : FlatVampMotionValidator(si, env), limit_(limit)
        {
        }
        using FlatVampMotionValidator::checkMotion;
        bool checkMotion(const ob::State *a, const ob::State *b) const override
        {
            if (const auto motion = stateSpace_->steer(a, b))
            {
                Eigen::VectorXd acc(DIM);
                for (const double t : {0., motion->duration()})
                {
                    motion->evaluate(t, 2u, acc);
                    for (unsigned j = 0; j < DIM; ++j)
                        if (std::abs(acc[j]) > limit_[j])
                        {
                            ++invalid_;
                            return false;
                        }
                }
            }
            return FlatVampMotionValidator::checkMotion(a, b);
        }

    private:
        Joints limit_;
    };

    template <typename T>
    T read(std::istream &in)
    {
        T value;
        if (!(in >> value))
            throw std::runtime_error("problem file ends early or is malformed");
        return value;
    }

    template <std::size_t N>
    std::array<double, N> readRow(std::istream &in)
    {
        std::array<double, N> row;
        for (auto &x : row)
            x = read<double>(in);
        return row;
    }

    double seconds(Clock::time_point a, Clock::time_point b)
    {
        return std::chrono::duration<double>(b - a).count();
    }
}  // namespace

int main(int argc, char **argv)
{
    if (argc != 3)
        return std::cerr << "usage: ompl_flask PROBLEMS RESULTS\n", 2;
    ompl::msg::setLogLevel(ompl::msg::LOG_ERROR);
    std::ifstream in(argv[1]);
    std::FILE *out = std::fopen(argv[2], "w");
    if (!in || out == nullptr)
        return std::cerr << "cannot open " << argv[1] << " or " << argv[2] << "\n", 2;

    const double rho = read<double>(in), range = read<double>(in), limit = read<double>(in);
    const double samplesPerRad = read<double>(in);
    const bool limitAcceleration = read<int>(in), simplify = read<int>(in);
    ompl::RNG::setSeed(read<unsigned>(in));
    const auto lower = readRow<DIM>(in), upper = readRow<DIM>(in);
    const auto speed = readRow<DIM>(in), acceleration = readRow<DIM>(in);
    const int count = read<int>(in);

    for (int problem = 0; problem < count; ++problem)
    {
        const auto q0 = readRow<DIM>(in), q1 = readRow<DIM>(in);
        std::vector<std::array<double, 4>> spheres(read<int>(in));
        for (auto &row : spheres)
            row = readRow<4>(in);
        std::vector<std::array<double, 7>> capsules(read<int>(in));
        for (auto &row : capsules)
            row = readRow<7>(in);
        std::vector<std::array<double, 15>> boxes(read<int>(in));
        for (auto &row : boxes)
            row = readRow<15>(in);

        const auto began = Clock::now();
        vamp::collision::Environment<float> world;
        for (const auto &s : spheres)
            world.spheres.emplace_back(vamp::collision::factory::sphere::flat(s[0], s[1], s[2], s[3]));
        for (const auto &c : capsules)
            world.capsules.emplace_back(
                vamp::collision::factory::capsule::endpoints::flat(c[0], c[1], c[2], c[3], c[4], c[5], c[6]));
        for (const auto &b : boxes)
            world.cuboids.emplace_back(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11],
                                       b[12], b[13], b[14]);
        world.sort();
        const Environment environment(world);

        auto output = std::make_shared<ompl::vamp::VampStateSpace<Robot>>();
        ob::RealVectorBounds positions(DIM), speeds(DIM);
        for (unsigned j = 0; j < DIM; ++j)
        {
            positions.setLow(j, lower[j]);
            positions.setHigh(j, upper[j]);
            speeds.setLow(j, -speed[j]);
            speeds.setHigh(j, speed[j]);
        }
        output->setBounds(positions);
        auto space = std::make_shared<ob::FlatStateSpace>(output, 2u);
        space->getDerivativeSpace(1u)->setBounds(speeds);
        space->setRho(rho);

        og::SimpleSetup setup(space);
        const auto &si = setup.getSpaceInformation();
        si->setStateValidityCheckingResolution(1. / (samplesPerRad * output->getMaximumExtent()));
        auto outputInformation = std::make_shared<ob::SpaceInformation>(space->getOutputSpace());
        auto collision =
            std::make_shared<ompl::vamp::VampStateValidityChecker<Robot>>(outputInformation, environment);
        setup.setStateValidityChecker(
            [space = space.get(), collision](const ob::State *state) {
                return space->satisfiesBounds(state) &&
                       collision->isValid(state->as<ob::FlatStateSpace::StateType>()->output());
            });
        if (limitAcceleration)
            si->setMotionValidator(std::make_shared<AccelerationLimited>(si, environment, acceleration));
        else
            si->setMotionValidator(std::make_shared<ompl::vamp::FlatVampMotionValidator<Robot>>(si, environment));
        setup.setOptimizationObjective(std::make_shared<ob::FlatEffortObjective>(si));

        const auto atRest = [&](const Joints &q) {
            ob::ScopedState<> state(space);
            Eigen::MatrixXd flat = Eigen::MatrixXd::Zero(2, DIM);
            flat.row(0) = Eigen::Map<const Eigen::RowVectorXd>(q.data(), DIM);
            space->fromFlatState(flat, state.get());
            return state;
        };
        const auto start = atRest(q0), goal = atRest(q1);
        setup.setStartAndGoalStates(start, goal);
        auto planner = std::make_shared<og::RRTConnect>(si);
        if (range > 0)
            planner->setRange(range);
        setup.setPlanner(planner);
        setup.setup();

        const auto ready = Clock::now();
        if (!si->isValid(start.get()) || !si->isValid(goal.get()))
        {
            std::fprintf(out, "-1 0 0 0 0\n");
            continue;
        }
        const bool solved = setup.solve(limit) == ob::PlannerStatus::EXACT_SOLUTION;
        const auto planned = Clock::now();
        if (!solved)
        {
            std::fprintf(out, "0 %.9g %.9g 0 0\n", seconds(began, ready), seconds(ready, planned));
            continue;
        }
        auto &path = setup.getSolutionPath();
        if (simplify)
            setup.getPathSimplifier()->reduceVertices(path);  // what OMPL's flatPlanning guide recommends
        const auto done = Clock::now();

        std::fprintf(out, "1 %.9g %.9g %.9g %zu", seconds(began, ready), seconds(ready, planned),
                     seconds(planned, done), path.getStateCount());
        double t = 0;
        Eigen::MatrixXd flat(2, DIM);
        for (std::size_t k = 0; k < path.getStateCount(); ++k)
        {
            if (k > 0)
                if (const auto motion = space->steer(path.getState(k - 1), path.getState(k)))
                    t += motion->duration();
            space->toFlatState(path.getState(k), flat);
            for (int level = 0; level < 2; ++level)
                for (unsigned j = 0; j < DIM; ++j)
                    std::fprintf(out, " %.17g", flat(level, j));
            std::fprintf(out, " %.17g", t);
        }
        std::fputc('\n', out);
    }
    return std::fclose(out) == 0 ? 0 : 1;
}
