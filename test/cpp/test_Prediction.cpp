#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Prediction
#include <boost/test/unit_test.hpp>
#include <boost/test/data/test_case.hpp>
#include <boost/test/data/monomorphic.hpp>
#include <boost/filesystem.hpp>
#include "fileHelpers.h"
#include "ExamplePrediction.h"
#include "tolerance.h"
#ifdef N2P2_GPU
#include "GpuForceAssembly.h"
#include "gpuTest.h"
#endif

#include "Atom.h"
#include "Structure.h"
#include "Prediction.h"
#include "utility.h"
#include <algorithm> // std::max
#include <cmath>   // std::fabs
#include <cstddef> // std::size_t
#include <fstream> // std::ifstream, std::ofstream
#include <map>     // std::map
#include <stdexcept> // std::runtime_error
#include <limits> // std::numeric_limits
#include <string> // std::string, std::string::find_last_of
#include <vector> // std::vector

using namespace std;
using namespace nnp;

namespace bdata = boost::unit_test::data;
namespace bfs = boost::filesystem;

Tolerance const tolerance =
    buildTolerance(Tolerance(1000.0 * numeric_limits<double>::epsilon()));

BoostDataContainer<ExamplePrediction> container;

BOOST_AUTO_TEST_SUITE(RegressionTests)

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       PredictStructure_CorrectEnergiesForces,
                       bdata::make(container.examples),
                       example)
{
    BOOST_REQUIRE(copy_directory_recursively(example.pathData, "test"));
    bfs::current_path("test");

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    BOOST_TEST_INFO(example.name + " Potential energy");
    REQUIRE_CLOSE_TO_REFERENCE(example.energy, p.structure.energy, tolerance);

    for (size_t i = 0; i < p.structure.atoms.size(); ++i)
    {
        Vec3D const& f = p.structure.atoms.at(i).f;
        Vec3D const& fRef = example.forces.at(i);
        BOOST_TEST_INFO(example.name + " Atom " << i << " fx");
        REQUIRE_CLOSE_TO_REFERENCE(fRef[0], f[0], tolerance);
        BOOST_TEST_INFO(example.name + " Atom " << i << " fy");
        REQUIRE_CLOSE_TO_REFERENCE(fRef[1], f[1], tolerance);
        BOOST_TEST_INFO(example.name + " Atom " << i << " fz");
        REQUIRE_CLOSE_TO_REFERENCE(fRef[2], f[2], tolerance);
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_AUTO_TEST_SUITE_END()

// A model trained with normalized units (nnp-norm) and its exact copy in the
// units of the training data must give the same results. The copy drops the
// normalization keywords, moves the mean energy per atom into the atomic
// energy offsets and divides the output layer of the short-range networks
// (linear activation) by conv_energy; charge widths, hardness and
// electronegativity networks are already stored in the units of the data.

// Write the copy of the model in directory "physical".
void writePhysicalCopy()
{
    vector<string> settings;
    double meanEnergy = 0.0;
    double convEnergy = 1.0;
    {
        ifstream in("physical/input.nn");
        string line;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line.substr(0, line.find('#'))));
            if (!t.empty() && t.at(0) == "mean_energy")
            {
                meanEnergy = stod(t.at(1));
                continue;
            }
            if (!t.empty() && t.at(0) == "conv_energy")
            {
                convEnergy = stod(t.at(1));
                continue;
            }
            if (!t.empty() && (t.at(0) == "conv_length" ||
                               t.at(0) == "conv_charge")) continue;
            settings.push_back(line);
            if (!t.empty() && t.at(0) == "elements")
            {
                for (size_t i = 1; i < t.size(); ++i)
                {
                    settings.push_back(strpr("atom_energy %s %24.16E",
                                             t.at(i).c_str(),
                                             meanEnergy));
                }
            }
        }
    }
    BOOST_REQUIRE(convEnergy != 1.0);
    {
        ofstream out("physical/input.nn");
        for (auto const& line : settings) out << line << "\n";
    }
    for (bfs::directory_iterator it("physical");
         it != bfs::directory_iterator(); ++it)
    {
        string const name = it->path().filename().string();
        if (name.find("weights.") != 0) continue;
        vector<vector<string>> rows;
        vector<string> lines;
        size_t outputLayer = 0;
        {
            ifstream in(it->path().string());
            string line;
            while (getline(in, line))
            {
                lines.push_back(line);
                vector<string> t = split(reduce(line));
                if (t.size() == 7 && t.at(1) == "a")
                {
                    outputLayer = max(outputLayer, (size_t)stoi(t.at(5)));
                }
            }
        }
        BOOST_REQUIRE(outputLayer > 0);
        ofstream out(it->path().string());
        for (auto const& line : lines)
        {
            vector<string> t = split(reduce(line));
            bool const output = line.find("#") != 0 && t.size() >= 4 &&
                ((t.at(1) == "a" && t.size() == 7 &&
                  (size_t)stoi(t.at(5)) == outputLayer) ||
                 (t.at(1) == "b" && (size_t)stoi(t.at(3)) == outputLayer));
            if (!output)
            {
                out << line << "\n";
                continue;
            }
            out << strpr("%24.16E", stod(t.at(0)) / convEnergy);
            for (size_t i = 1; i < t.size(); ++i) out << " " << t.at(i);
            out << "\n";
        }
    }
}

struct PredictionResult
{
    double         energy;
    vector<double> charges;
    vector<double> forces;
};

PredictionResult predictInDirectory(string const& directory)
{
    bfs::current_path(directory);
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    bfs::current_path("..");
    PredictionResult r;
    r.energy = p.structure.energy;
    for (auto const& a : p.structure.atoms)
    {
        r.charges.push_back(a.charge);
        for (size_t c = 0; c < 3; ++c) r.forces.push_back(a.f[c]);
    }
    return r;
}

BOOST_AUTO_TEST_SUITE(NormalizationTests)

BOOST_FIXTURE_TEST_CASE(NormalizedModel_MatchesCopyInUnitsOfData,
                        FixtureRepairDir)
{
    string const example = "../../examples/nnp-predict/H2O_SPCFw_4G";
    BOOST_REQUIRE(copy_directory_recursively(example, "normalized"));
    BOOST_REQUIRE(copy_directory_recursively(example, "physical"));
    writePhysicalCopy();

    PredictionResult const n = predictInDirectory("normalized");
    PredictionResult const p = predictInDirectory("physical");

    Tolerance const t(1.0E-10 * fabs(p.energy));
    REQUIRE_CLOSE_TO_REFERENCE(p.energy, n.energy, t);
    BOOST_REQUIRE_EQUAL(p.charges.size(), n.charges.size());
    for (size_t i = 0; i < p.charges.size(); ++i)
    {
        BOOST_TEST_INFO("Atom " << i << " charge");
        REQUIRE_CLOSE_TO_REFERENCE(p.charges.at(i),
                                   n.charges.at(i),
                                   Tolerance(1.0E-10));
    }
    for (size_t i = 0; i < p.forces.size(); ++i)
    {
        BOOST_TEST_INFO("Force component " << i);
        REQUIRE_CLOSE_TO_REFERENCE(p.forces.at(i),
                                   n.forces.at(i),
                                   Tolerance(1.0E-10));
    }

    bfs::remove_all("normalized");
    bfs::remove_all("physical");
}

BOOST_FIXTURE_TEST_CASE(ModelInOtherUnits_MatchesNormalizedModel,
                        FixtureRepairDir)
{
    // The same model converted to eV and Angstrom without normalization
    // (four_pi_epsilon != 1, see
    // examples/interface-LAMMPS/H2O_SPCFw_4G_metal), with the structure
    // converted to Angstrom.
    double const cflength = 1.8897261328; // Angstrom -> Bohr
    double const cfenergy = 0.0367493254; // eV -> Hartree
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_SPCFw_4G", "reference"));
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/interface-LAMMPS/H2O_SPCFw_4G_metal/hdnnp-data",
        "metal"));
    {
        ifstream in("reference/input.data");
        ofstream out("metal/input.data");
        string line;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line));
            if (!t.empty() && (t.at(0) == "lattice" || t.at(0) == "atom"))
            {
                for (size_t i = 1; i < 4; ++i)
                {
                    t.at(i) = strpr("%.16E", stod(t.at(i)) / cflength);
                }
                line = "";
                for (auto const& w : t) line += w + " ";
            }
            out << line << "\n";
        }
    }

    PredictionResult const n = predictInDirectory("reference");
    PredictionResult const m = predictInDirectory("metal");

    // Remaining differences: the Ewald sums are truncated in different
    // units.
    REQUIRE_CLOSE_TO_REFERENCE(n.energy / cfenergy,
                               m.energy,
                               Tolerance(1.0E-6 * fabs(m.energy)));
    BOOST_REQUIRE_EQUAL(n.charges.size(), m.charges.size());
    for (size_t i = 0; i < n.charges.size(); ++i)
    {
        BOOST_TEST_INFO("Atom " << i << " charge");
        REQUIRE_CLOSE_TO_REFERENCE(n.charges.at(i),
                                   m.charges.at(i),
                                   Tolerance(1.0E-6));
    }
    for (size_t i = 0; i < n.forces.size(); ++i)
    {
        BOOST_TEST_INFO("Force component " << i);
        REQUIRE_CLOSE_TO_REFERENCE(n.forces.at(i) * cflength / cfenergy,
                                   m.forces.at(i),
                                   Tolerance(1.0E-5));
    }

    bfs::remove_all("reference");
    bfs::remove_all("metal");
}

BOOST_AUTO_TEST_SUITE_END()

// Committee of 2G-HDNNPs (examples/nnp-predict/H2O_RPBE-D3_Committee, 8
// members in prediction mode): compared with each member evaluated alone,
// as an ordinary 2G-HDNNP.

// Copy of the settings file with the committee keywords removed
// (mode == "") or with committee_mode set to the given mode.
void writeCommitteeSettings(string const& fileName, string const& mode)
{
    vector<string> lines;
    {
        ifstream in("input.nn");
        string line;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line.substr(0, line.find('#'))));
            if (!t.empty() && t.at(0).find("committee_") == 0)
            {
                if (mode == "") continue;
                if (t.at(0) == "committee_mode")
                {
                    line = "committee_mode " + mode;
                }
            }
            lines.push_back(line);
        }
    }
    ofstream out(fileName);
    for (auto const& line : lines) out << line << "\n";
}

struct CommitteeMemberResult
{
    double        energy;
    vector<Vec3D> forces;
};

CommitteeMemberResult predictCommitteeMember(size_t const c)
{
    Prediction p;
    p.log.writeToStdout = false;
    p.fileNameSettings = "input-single.nn";
    if (c > 0)
    {
        p.formatWeightsFilesShort = strpr("nnp-data-%zu/weights.%%03zu.data",
                                          c);
    }
    p.setup();
    p.readStructureFromFile();
    p.predict();
    CommitteeMemberResult r;
    r.energy = p.structure.energy;
    for (auto const& a : p.structure.atoms) r.forces.push_back(a.f);
    return r;
}

// The charge equilibration of a structure repeated (e.g. with other
// electronegativities or hardness, as for each member of a committee) must
// give the same 4G-HDNNP forces: the derivatives of its matrix
// (Atom::dAdrQ) were added to those of the previous one.
BOOST_AUTO_TEST_SUITE(RepeatedEvaluationTests)

// A structure predicted twice (neighbor list, symmetry functions and charge
// equilibration again): same energy, forces and charges. The neighbor list
// of the second call was appended to the first one (2G: H2O_RPBE-D3,
// normalized model; 4G: H2O_RPBE-D3_4G).
void requireRepeatedPredictionSame(string const& name)
{
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + name, "test"));
    bfs::current_path("test");

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    double const energy = p.structure.energy;
    vector<Vec3D> forces;
    vector<double> charges;
    for (auto const& a : p.structure.atoms)
    {
        forces.push_back(a.f);
        charges.push_back(a.charge);
    }
    // predict() leaves the structure in physical units.
    if (p.useNormalization())
    {
        p.structure.toNormalizedUnits(p.getMeanEnergy(),
                                      p.getConvEnergy(),
                                      p.getConvLength(),
                                      p.getConvCharge());
    }
    p.predict();
    BOOST_TEST_INFO(name << " energy");
    REQUIRE_CLOSE_TO_REFERENCE(energy, p.structure.energy,
                               Tolerance(0.0, 1.0E-13));
    for (size_t i = 0; i < p.structure.atoms.size(); ++i)
    {
        Atom const& a = p.structure.atoms.at(i);
        BOOST_TEST_INFO(name << " atom " << i << " charge");
        REQUIRE_CLOSE_TO_REFERENCE(charges.at(i), a.charge,
                                   Tolerance(1.0E-12, 1.0E-12));
        for (size_t k = 0; k < 3; ++k)
        {
            BOOST_TEST_INFO(name << " atom " << i << " force " << k);
            REQUIRE_CLOSE_TO_REFERENCE(forces.at(i)[k], a.f[k],
                                       Tolerance(1.0E-12, 1.0E-12));
        }
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(RepeatedPrediction2G_Same, FixtureRepairDir)
{
    requireRepeatedPredictionSame("H2O_RPBE-D3");
}

BOOST_FIXTURE_TEST_CASE(RepeatedPrediction4G_Same, FixtureRepairDir)
{
    requireRepeatedPredictionSame("H2O_RPBE-D3_4G");
}

BOOST_FIXTURE_TEST_CASE(RepeatedChargeEquilibration4G_SameForces,
                        FixtureRepairDir)
{
    string const example = "../../examples/nnp-predict/H2O_RPBE-D3_4G";
    BOOST_REQUIRE(copy_directory_recursively(example, "test"));
    bfs::current_path("test");

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    vector<Vec3D> forces;
    for (auto const& a : p.structure.atoms) forces.push_back(a.f);
    // Same structure, neighbor lists and networks: only the charge
    // equilibration with its derivatives and the forces again.
    p.chargeEquilibration(p.structure, true);
    p.calculateForces(p.structure);
    for (size_t i = 0; i < p.structure.atoms.size(); ++i)
    {
        for (size_t k = 0; k < 3; ++k)
        {
            BOOST_TEST_INFO("Atom " << i << " force component " << k);
            REQUIRE_CLOSE_TO_REFERENCE(forces.at(i)[k],
                                       p.structure.atoms.at(i).f[k],
                                       Tolerance(1.0E-12, 1.0E-12));
        }
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_AUTO_TEST_SUITE_END()

BOOST_AUTO_TEST_SUITE(CommitteeTests)

BOOST_FIXTURE_TEST_CASE(CommitteePrediction_MatchesMembersEvaluatedAlone,
                        FixtureRepairDir)
{
    string const example = "../../examples/nnp-predict/H2O_RPBE-D3_Committee";
    BOOST_REQUIRE(copy_directory_recursively(example, "test"));
    bfs::current_path("test");
    writeCommitteeSettings("input-single.nn", "");
    writeCommitteeSettings("input-validation.nn", "validation");

    size_t const n = 8;
    vector<CommitteeMemberResult> members;
    for (size_t c = 0; c < n; ++c) members.push_back(predictCommitteeMember(c));

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    Structure const& s = p.structure;
    BOOST_REQUIRE_EQUAL(s.energyCom.size(), n);

    Tolerance const te(0.0, 1.0E-13);
    Tolerance const tf(1.0E-12, 1.0E-12);
    double energy = 0.0;
    for (size_t c = 0; c < n; ++c)
    {
        BOOST_TEST_INFO("Member " << c << " energy");
        REQUIRE_CLOSE_TO_REFERENCE(members.at(c).energy, s.energyCom.at(c), te);
        energy += members.at(c).energy / n;
    }
    BOOST_TEST_INFO("Committee energy");
    REQUIRE_CLOSE_TO_REFERENCE(energy, s.energy, te);
    double sum = 0.0;
    for (size_t c = 0; c < n; ++c)
    {
        sum += (energy - members.at(c).energy) * (energy - members.at(c).energy);
    }
    BOOST_TEST_INFO("Committee energy disagreement");
    REQUIRE_CLOSE_TO_REFERENCE(sqrt(sum / n),
                               s.committeeDisagreement,
                               Tolerance(1.0E-10 * fabs(energy)));

    for (size_t i = 0; i < s.atoms.size(); ++i)
    {
        Atom const& a = s.atoms.at(i);
        BOOST_REQUIRE_EQUAL(a.fCom.size(), n);
        for (size_t k = 0; k < 3; ++k)
        {
            double f = 0.0;
            for (size_t c = 0; c < n; ++c)
            {
                BOOST_TEST_INFO("Atom " << i << " member " << c
                                << " force component " << k);
                REQUIRE_CLOSE_TO_REFERENCE(members.at(c).forces.at(i)[k],
                                           a.fCom.at(c)[k],
                                           tf);
                f += members.at(c).forces.at(i)[k] / n;
            }
            BOOST_TEST_INFO("Atom " << i << " force component " << k);
            REQUIRE_CLOSE_TO_REFERENCE(f, a.f[k], tf);
            double d = 0.0;
            for (size_t c = 0; c < n; ++c)
            {
                double const diff = f - members.at(c).forces.at(i)[k];
                d += diff * diff;
            }
            BOOST_TEST_INFO("Atom " << i << " force disagreement " << k);
            REQUIRE_CLOSE_TO_REFERENCE(sqrt(d / n),
                                       a.committeeDisagreement[k],
                                       tf);
        }
    }

    // Validation mode: member 0 is used, the others give the disagreement.
    Prediction v;
    v.log.writeToStdout = false;
    v.fileNameSettings = "input-validation.nn";
    v.setup();
    v.readStructureFromFile();
    v.predict();
    BOOST_TEST_INFO("Validation energy");
    REQUIRE_CLOSE_TO_REFERENCE(members.at(0).energy, v.structure.energy, te);
    for (size_t i = 0; i < v.structure.atoms.size(); ++i)
    {
        for (size_t k = 0; k < 3; ++k)
        {
            BOOST_TEST_INFO("Validation atom " << i << " force " << k);
            REQUIRE_CLOSE_TO_REFERENCE(members.at(0).forces.at(i)[k],
                                       v.structure.atoms.at(i).f[k],
                                       tf);
        }
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(CommitteeSettings_MissingDataKeyword_Throws,
                        FixtureRepairDir)
{
    string const example = "../../examples/nnp-predict/H2O_RPBE-D3_Committee";
    BOOST_REQUIRE(copy_directory_recursively(example, "test"));
    bfs::current_path("test");
    {
        ifstream in("input.nn");
        ofstream out("input-nodata.nn");
        string line;
        while (getline(in, line))
        {
            if (line.find("committee_data") == 0) continue;
            out << line << "\n";
        }
    }
    Prediction p;
    p.log.writeToStdout = false;
    p.fileNameSettings = "input-nodata.nn";
    BOOST_REQUIRE_THROW(p.setup(), runtime_error);

    bfs::current_path("..");
    bfs::remove_all("test");
}

// Members with their own input.nn or scaling.data must agree with the main
// settings in normalization, atomic energy offsets and scaling.

// Copy of the committee example in "test" (current directory afterwards).
void enterCommitteeCopy()
{
    string const example = "../../examples/nnp-predict/H2O_RPBE-D3_Committee";
    BOOST_REQUIRE(copy_directory_recursively(example, "test"));
    bfs::current_path("test");
}

// Replace the first line of a file starting with the given keyword (or
// append the line if keyword is not found and append is true).
void replaceLine(string const& fileName,
                 string const& keyword,
                 string const& newLine,
                 bool const    append = false)
{
    vector<string> lines;
    bool found = false;
    {
        ifstream in(fileName);
        string line;
        while (getline(in, line))
        {
            if (!found && line.find(keyword) == 0)
            {
                line = newLine;
                found = true;
            }
            lines.push_back(line);
        }
    }
    if (!found && append) lines.push_back(newLine);
    BOOST_REQUIRE(found || append);
    ofstream out(fileName);
    for (auto const& line : lines) out << line << "\n";
}

void requireCommitteeSetupThrows()
{
    Prediction p;
    p.log.writeToStdout = false;
    BOOST_REQUIRE_THROW(p.setup(), runtime_error);
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_DifferentNormalization_Throws,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    replaceLine("nnp-data-3/input.nn",
                "conv_energy",
                "conv_energy   2.5E+02");
    requireCommitteeSetupThrows();
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_DifferentEnergyOffsets_Throws,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    replaceLine("nnp-data-5/input.nn",
                "atom_energy",
                "atom_energy H -0.45890771",
                true);
    requireCommitteeSetupThrows();
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_DifferentScaling_Throws,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    // Change the maximum of the first symmetry function of member 2.
    vector<string> lines;
    {
        ifstream in("nnp-data-2/scaling.data");
        string line;
        bool changed = false;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line));
            if (!changed && !t.empty() && t.at(0).at(0) != '#')
            {
                t.at(3) = strpr("%24.16E", 1.01 * stod(t.at(3)) + 1.0E-3);
                line = "";
                for (auto const& c : t) line += c + " ";
                changed = true;
            }
            lines.push_back(line);
        }
        BOOST_REQUIRE(changed);
    }
    {
        ofstream out("nnp-data-2/scaling.data");
        for (auto const& line : lines) out << line << "\n";
    }
    requireCommitteeSetupThrows();
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_DifferentSymmetryFunction_Throws,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    // Change one parameter of the first symmetry function of member 4 (same
    // number of weights, so only the comparison of the settings notices).
    vector<string> lines;
    {
        ifstream in("nnp-data-4/input.nn");
        string line;
        bool changed = false;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line.substr(0, line.find('#'))));
            if (!changed && !t.empty() && t.at(0) == "symfunction_short")
            {
                t.at(4) = strpr("%.6f", 1.1 * stod(t.at(4)) + 0.01);
                line = "";
                for (auto const& c : t) line += c + " ";
                changed = true;
            }
            lines.push_back(line);
        }
        BOOST_REQUIRE(changed);
    }
    {
        ofstream out("nnp-data-4/input.nn");
        for (auto const& line : lines) out << line << "\n";
    }
    requireCommitteeSetupThrows();
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_DifferentTopology_Throws,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    replaceLine("nnp-data-6/input.nn",
                "global_nodes_short",
                "global_nodes_short 20 20");
    requireCommitteeSetupThrows();
}

// Identical scaling data are accepted also if they contain "nan" (e.g. the
// sigma of a symmetry function with a single value in the data set), which
// never compares equal as a number.
BOOST_FIXTURE_TEST_CASE(CommitteeMembers_IdenticalScalingWithNaN_Accepted,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    vector<string> files = {"scaling.data"};
    for (size_t c = 1; c < 8; ++c)
    {
        files.push_back(strpr("nnp-data-%zu/scaling.data", c));
    }
    for (auto const& f : files)
    {
        vector<string> lines;
        bool changed = false;
        {
            ifstream in(f);
            string line;
            while (getline(in, line))
            {
                vector<string> t = split(reduce(line));
                if (!changed && !t.empty() && t.at(0).at(0) != '#')
                {
                    // Column 6: sigma, not used by the scaling of this model.
                    t.at(5) = "-NAN";
                    line = "";
                    for (auto const& c : t) line += c + " ";
                    changed = true;
                }
                lines.push_back(line);
            }
        }
        BOOST_REQUIRE(changed);
        ofstream out(f);
        for (auto const& line : lines) out << line << "\n";
    }
    Prediction p;
    p.log.writeToStdout = false;
    BOOST_REQUIRE_NO_THROW(p.setup());
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(CommitteeMembers_OnlyWeights_Accepted,
                        FixtureRepairDir)
{
    enterCommitteeCopy();
    for (size_t c = 1; c < 8; ++c)
    {
        bfs::remove(strpr("nnp-data-%zu/input.nn", c));
        bfs::remove(strpr("nnp-data-%zu/scaling.data", c));
    }
    Prediction p;
    p.log.writeToStdout = false;
    BOOST_REQUIRE_NO_THROW(p.setup());
    bfs::current_path("..");
    bfs::remove_all("test");
}

// Committee of 4G-HDNNPs: three members made from the 4G example
// (examples/nnp-predict/H2O_RPBE-D3_4G) with different atomic hardness, so
// that each member has its own charges, electrostatic energy and short-range
// energy. Compared with each member evaluated alone.

struct Committee4GMemberResult
{
    double         energy;
    vector<Vec3D>  forces;
    vector<double> charges;
};

void scaleHardness(string const& fileName, double const factor)
{
    double const h = readColumnsFromFile(fileName, {0}).at(0).at(0);
    ofstream out(fileName);
    out << strpr("%24.16E\n", factor * h);
}

// Directory "test" (current directory afterwards) with the committee in
// prediction mode (input.nn) and validation mode (input-validation.nn),
// member c in nnp-data-c (c > 0) and as a single model in single-c.
size_t const committee4GSize = 3;

void setupCommittee4G()
{
    string const example = "../../examples/nnp-predict/H2O_RPBE-D3_4G";
    BOOST_REQUIRE(copy_directory_recursively(example, "test"));
    bfs::current_path("test");
    bfs::copy_file("input.nn", "input-single.nn");
    {
        ofstream out("input.nn", ios::app);
        out << "\ncommittee_mode prediction\n";
        out << strpr("committee_data nnp-data %zu\n", committee4GSize);
    }
    writeCommitteeSettings("input-validation.nn", "validation");

    double const factorH[] = {1.0, 0.9, 1.05};
    double const factorO[] = {1.0, 1.1, 0.95};
    vector<string> const model = {"scaling.data",
                                  "weights.001.data",
                                  "weights.008.data",
                                  "weightse.001.data",
                                  "weightse.008.data",
                                  "hardness.001.data",
                                  "hardness.008.data"};
    for (size_t c = 0; c < committee4GSize; ++c)
    {
        string const single = strpr("single-%zu", c);
        bfs::create_directory(single);
        for (auto const& f : model) bfs::copy_file(f, single + "/" + f);
        bfs::copy_file("input.data", single + "/input.data");
        bfs::copy_file("input-single.nn", single + "/input.nn");
        scaleHardness(single + "/hardness.001.data", factorH[c]);
        scaleHardness(single + "/hardness.008.data", factorO[c]);
        if (c == 0) continue;
        string const member = strpr("nnp-data-%zu", c);
        bfs::create_directory(member);
        for (auto const& f : model)
        {
            bfs::copy_file(single + "/" + f, member + "/" + f);
        }
    }
}

Committee4GMemberResult predictCommittee4GMember(size_t const c)
{
    bfs::current_path(strpr("single-%zu", c));
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    Committee4GMemberResult r;
    r.energy = p.structure.energy;
    for (auto const& a : p.structure.atoms)
    {
        r.forces.push_back(a.f);
        r.charges.push_back(a.charge);
    }
    bfs::current_path("..");
    return r;
}

BOOST_FIXTURE_TEST_CASE(Committee4GPrediction_MatchesMembersEvaluatedAlone,
                        FixtureRepairDir)
{
    setupCommittee4G();
    size_t const n = committee4GSize;
    vector<Committee4GMemberResult> members;
    for (size_t c = 0; c < n; ++c)
    {
        members.push_back(predictCommittee4GMember(c));
    }
    // The members must really differ (own charges).
    double maxChargeDiff = 0.0;
    for (size_t i = 0; i < members.at(0).charges.size(); ++i)
    {
        maxChargeDiff = max(maxChargeDiff,
                            fabs(members.at(1).charges.at(i)
                                 - members.at(0).charges.at(i)));
    }
    BOOST_REQUIRE_GT(maxChargeDiff, 1.0E-4);

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.readStructureFromFile();
    p.predict();
    Structure const& s = p.structure;
    BOOST_REQUIRE_EQUAL(s.energyCom.size(), n);

    Tolerance const te(0.0, 1.0E-13);
    Tolerance const tf(1.0E-12, 1.0E-12);
    double energy = 0.0;
    for (size_t c = 0; c < n; ++c)
    {
        BOOST_TEST_INFO("Member " << c << " energy");
        REQUIRE_CLOSE_TO_REFERENCE(members.at(c).energy, s.energyCom.at(c), te);
        energy += members.at(c).energy / n;
    }
    BOOST_TEST_INFO("Committee energy");
    REQUIRE_CLOSE_TO_REFERENCE(energy, s.energy, te);
    double sum = 0.0;
    for (size_t c = 0; c < n; ++c)
    {
        sum += (energy - members.at(c).energy) * (energy - members.at(c).energy);
    }
    BOOST_TEST_INFO("Committee energy disagreement");
    REQUIRE_CLOSE_TO_REFERENCE(sqrt(sum / n),
                               s.committeeDisagreement,
                               Tolerance(1.0E-10 * fabs(energy)));

    double totalCharge = 0.0;
    double totalCharge0 = 0.0;
    for (size_t i = 0; i < s.atoms.size(); ++i)
    {
        Atom const& a = s.atoms.at(i);
        BOOST_REQUIRE_EQUAL(a.chargeCom.size(), n);
        BOOST_REQUIRE_EQUAL(a.fCom.size(), n);
        double q = 0.0;
        for (size_t c = 0; c < n; ++c)
        {
            BOOST_TEST_INFO("Atom " << i << " member " << c << " charge");
            REQUIRE_CLOSE_TO_REFERENCE(members.at(c).charges.at(i),
                                       a.chargeCom.at(c),
                                       tf);
            q += members.at(c).charges.at(i) / n;
        }
        BOOST_TEST_INFO("Atom " << i << " charge");
        REQUIRE_CLOSE_TO_REFERENCE(q, a.charge, tf);
        double d = 0.0;
        for (size_t c = 0; c < n; ++c)
        {
            double const diff = q - members.at(c).charges.at(i);
            d += diff * diff;
        }
        BOOST_TEST_INFO("Atom " << i << " charge disagreement");
        REQUIRE_CLOSE_TO_REFERENCE(sqrt(d / n), a.chargeDisagreement, tf);
        totalCharge += a.charge;
        totalCharge0 += members.at(0).charges.at(i);

        for (size_t k = 0; k < 3; ++k)
        {
            double f = 0.0;
            for (size_t c = 0; c < n; ++c)
            {
                BOOST_TEST_INFO("Atom " << i << " member " << c
                                << " force component " << k);
                REQUIRE_CLOSE_TO_REFERENCE(members.at(c).forces.at(i)[k],
                                           a.fCom.at(c)[k],
                                           tf);
                f += members.at(c).forces.at(i)[k] / n;
            }
            BOOST_TEST_INFO("Atom " << i << " force component " << k);
            REQUIRE_CLOSE_TO_REFERENCE(f, a.f[k], tf);
            double d = 0.0;
            for (size_t c = 0; c < n; ++c)
            {
                double const diff = f - members.at(c).forces.at(i)[k];
                d += diff * diff;
            }
            BOOST_TEST_INFO("Atom " << i << " force disagreement " << k);
            REQUIRE_CLOSE_TO_REFERENCE(sqrt(d / n),
                                       a.committeeDisagreement[k],
                                       tf);
        }
    }
    // Average charges keep the total charge of every member.
    BOOST_TEST_INFO("Total charge");
    REQUIRE_CLOSE_TO_REFERENCE(totalCharge0, totalCharge, Tolerance(1.0E-10));

    // Validation mode: member 0 is used, the others give the disagreement.
    Prediction v;
    v.log.writeToStdout = false;
    v.fileNameSettings = "input-validation.nn";
    v.setup();
    v.readStructureFromFile();
    v.predict();
    BOOST_TEST_INFO("Validation energy");
    REQUIRE_CLOSE_TO_REFERENCE(members.at(0).energy, v.structure.energy, te);
    for (size_t i = 0; i < v.structure.atoms.size(); ++i)
    {
        Atom const& a = v.structure.atoms.at(i);
        BOOST_TEST_INFO("Validation atom " << i << " charge");
        REQUIRE_CLOSE_TO_REFERENCE(members.at(0).charges.at(i), a.charge, tf);
        for (size_t k = 0; k < 3; ++k)
        {
            BOOST_TEST_INFO("Validation atom " << i << " force " << k);
            REQUIRE_CLOSE_TO_REFERENCE(members.at(0).forces.at(i)[k],
                                       a.f[k],
                                       tf);
        }
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

// A member trained with other electrostatics (here another Gaussian width)
// would be evaluated with the settings of the main directory: rejected.
BOOST_FIXTURE_TEST_CASE(Committee4GMember_DifferentGaussianWidth_Throws,
                        FixtureRepairDir)
{
    setupCommittee4G();
    bfs::copy_file("input-single.nn", "nnp-data-1/input.nn");
    // First entry (H 0.5858... in the example).
    replaceLine("nnp-data-1/input.nn", "fixed_gausswidth",
                "fixed_gausswidth H 0.7");
    requireCommitteeSetupThrows();
}

// Members may differ in settings not defining the model (e.g. the Ewald
// precision or the random seed of their training).
BOOST_FIXTURE_TEST_CASE(Committee4GMember_OtherEwaldPrecision_Accepted,
                        FixtureRepairDir)
{
    setupCommittee4G();
    bfs::copy_file("input-single.nn", "nnp-data-1/input.nn");
    replaceLine("nnp-data-1/input.nn", "ewald_prec", "ewald_prec 1.0E-5 1.0");
    Prediction p;
    p.log.writeToStdout = false;
    BOOST_REQUIRE_NO_THROW(p.setup());

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(Committee4GMember_MissingHardness_Throws,
                        FixtureRepairDir)
{
    setupCommittee4G();
    bfs::remove("nnp-data-2/hardness.008.data");
    Prediction p;
    p.log.writeToStdout = false;
    BOOST_REQUIRE_THROW(p.setup(), runtime_error);

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_AUTO_TEST_SUITE_END()

#ifdef N2P2_GPU
// Tests of the neural networks on the GPU against the CPU, in the same
// binary, with all prediction examples (2G and 4G).

vector<string> const predictionExamples = {"AlAuMgO_4G",
                                           "Anisole_SCAN",
                                           "Carbon_chain_4G",
                                           "Cu2S_PBE",
                                           "DMABN_SCAN",
                                           "Ethylbenzene_SCAN",
                                           "H2O_RPBE-D3",
                                           "H2O_RPBE-D3_4G",
                                           "H2O_SPCFw_4G"};

// Results of one prediction.
struct GpuPredictionResult
{
    double         energy;
    vector<double> atomEnergies;
    vector<double> charges;
    vector<Vec3D>  forces;
};

GpuPredictionResult predictOnce(Prediction& p)
{
    p.readStructureFromFile();
    p.predict();
    GpuPredictionResult r;
    r.energy = p.structure.energy;
    for (auto const& a : p.structure.atoms)
    {
        r.atomEnergies.push_back(a.energy);
        r.charges.push_back(a.charge);
        r.forces.push_back(a.f);
    }
    return r;
}

// Requires equal vectors, with round-off scaled by their largest entry.
void requireClose(vector<double> const& cpu,
                  vector<double> const& gpu,
                  string const&         what)
{
    BOOST_REQUIRE_EQUAL(cpu.size(), gpu.size());
    double scale = 1.0;
    for (double v : cpu) scale = max(scale, fabs(v));
    Tolerance const tolerance(gpuRelativeEvaluation * scale,
                              gpuRelativeEvaluation);
    for (size_t i = 0; i < cpu.size(); ++i)
    {
        BOOST_TEST_INFO(what << " " << i);
        REQUIRE_CLOSE_TO_REFERENCE(cpu.at(i), gpu.at(i), tolerance);
    }
}

BOOST_AUTO_TEST_SUITE(GpuTests)

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       Predict_Gpu_MatchesCpu,
                       bdata::make(predictionExamples),
                       name)
{
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + name, "test"));
    bfs::current_path("test");

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    GpuPredictionResult const gpu = predictOnce(p);
    bool const is4G = p.getNnpType() == Mode::NNPType::HDNNP_4G;
    // The charge equilibration is solved on the GPU.
    BOOST_REQUIRE_EQUAL(static_cast<bool>(p.structure.AGpu), is4G);
    vector<string> ids = {"short"};
    if (p.getNnpType() != Mode::NNPType::HDNNP_2G) ids.push_back("elec");
    for (auto const& id : ids) p.setNeuralNetworkGpuEnabled(id, false);
    BOOST_REQUIRE_EQUAL(p.getChargeEquilibrationGpuMaxAtoms(), 0);
    GpuPredictionResult const cpu = predictOnce(p);
    BOOST_REQUIRE(!p.structure.AGpu);

    BOOST_TEST_INFO(name);
    requireClose({cpu.energy}, {gpu.energy}, name + " energy");
    requireClose(cpu.atomEnergies, gpu.atomEnergies, name + " atom energy");
    requireClose(cpu.charges, gpu.charges, name + " charge");
    vector<double> forcesCpu;
    vector<double> forcesGpu;
    for (size_t i = 0; i < cpu.forces.size(); ++i)
    {
        for (size_t k = 0; k < 3; ++k)
        {
            forcesCpu.push_back(cpu.forces.at(i)[k]);
            forcesGpu.push_back(gpu.forces.at(i)[k]);
        }
    }
    requireClose(forcesCpu, forcesGpu, name + " force component");

    bfs::current_path("..");
    bfs::remove_all("test");
}

// Forces of the structure in input.data (current directory), calculated by
// evaluateNNP() (assembled on the CPU: first calculation with this
// geometry) and once more (assembled on the GPU).
void requireGpuForceAssemblyMatchesCpu(Prediction& p, string const& what)
{
    p.evaluateNNP(p.structure);
    vector<double> forcesCpu;
    for (auto const& a : p.structure.atoms)
    {
        for (size_t c = 0; c < 3; ++c) forcesCpu.push_back(a.f[c]);
    }
    size_t gpuBefore = 0;
    size_t cpuBefore = 0;
    p.getForceAssemblyCounts(gpuBefore, cpuBefore);
    p.calculateForces(p.structure);
    size_t gpuAfter = 0;
    size_t cpuAfter = 0;
    p.getForceAssemblyCounts(gpuAfter, cpuAfter);
    BOOST_REQUIRE_EQUAL(gpuAfter, gpuBefore + 1);
    BOOST_REQUIRE_EQUAL(cpuAfter, cpuBefore);
    vector<double> forcesGpu;
    for (auto const& a : p.structure.atoms)
    {
        for (size_t c = 0; c < 3; ++c) forcesGpu.push_back(a.f[c]);
    }
    requireClose(forcesCpu, forcesGpu, what + " force component");
}

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       ForceAssembly_Gpu_MatchesCpu,
                       bdata::make(predictionExamples),
                       name)
{
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + name, "test"));
    bfs::current_path("test");
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    BOOST_REQUIRE(p.isForceAssemblyGpuEnabled());
    // Topologies are built from derivatives on the host.
    p.setSymmetryFunctionGpuEnabled(false);
    p.readStructureFromFile();
    requireGpuForceAssemblyMatchesCpu(p, name);
    bfs::current_path("..");
    bfs::remove_all("test");
}

// Committee results of one structure: member energies and forces, the
// result used (average or member 0) and the disagreement.
struct GpuCommitteeResult
{
    vector<double> energyCom;
    double         energy;
    double         disagreement;
    vector<double> forcesCom;
    vector<double> forces;
    vector<double> forceDisagreement;
};

GpuCommitteeResult committeeResult(Structure const& s)
{
    GpuCommitteeResult r;
    r.energyCom = s.energyCom;
    r.energy = s.energy;
    r.disagreement = s.committeeDisagreement;
    for (auto const& a : s.atoms)
    {
        for (auto const& f : a.fCom)
        {
            for (size_t k = 0; k < 3; ++k) r.forcesCom.push_back(f[k]);
        }
        for (size_t k = 0; k < 3; ++k)
        {
            r.forces.push_back(a.f[k]);
            r.forceDisagreement.push_back(a.committeeDisagreement[k]);
        }
    }
    return r;
}

void requireCommitteeClose(GpuCommitteeResult const& cpu,
                           GpuCommitteeResult const& gpu,
                           string const&             what)
{
    requireClose(cpu.energyCom, gpu.energyCom, what + " member energy");
    requireClose({cpu.energy}, {gpu.energy}, what + " energy");
    requireClose({cpu.disagreement}, {gpu.disagreement},
                 what + " energy disagreement");
    requireClose(cpu.forcesCom, gpu.forcesCom, what + " member force");
    requireClose(cpu.forces, gpu.forces, what + " force");
    requireClose(cpu.forceDisagreement, gpu.forceDisagreement,
                 what + " force disagreement");
}

vector<string> const committeeModes = {"prediction", "validation"};

// Committee of 2G-HDNNPs (8 members) on the GPU (networks, symmetry
// functions and per-member forces) against the CPU.
BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       Committee_Gpu_MatchesCpu,
                       bdata::make(committeeModes),
                       mode)
{
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3_Committee", "test"));
    bfs::current_path("test");
    writeCommitteeSettings("input-mode.nn", mode);

    Prediction p;
    p.log.writeToStdout = false;
    p.fileNameSettings = "input-mode.nn";
    p.setup();
    BOOST_REQUIRE(p.isForceAssemblyGpuEnabled());
    size_t gpuBefore = 0;
    size_t cpuBefore = 0;
    p.getForceAssemblyCounts(gpuBefore, cpuBefore);
    p.readStructureFromFile();
    p.predict();
    size_t gpuAfter = 0;
    size_t cpuAfter = 0;
    p.getForceAssemblyCounts(gpuAfter, cpuAfter);
    BOOST_REQUIRE_EQUAL(gpuAfter, gpuBefore + 1);
    GpuCommitteeResult const gpu = committeeResult(p.structure);
    BOOST_REQUIRE_EQUAL(gpu.energyCom.size(), 8);

    // All members back on the CPU.
    p.setNeuralNetworkGpuEnabled("short", false);
    BOOST_REQUIRE(!p.isForceAssemblyGpuEnabled());
    p.readStructureFromFile();
    p.predict();
    GpuCommitteeResult const cpu = committeeResult(p.structure);

    requireCommitteeClose(cpu, gpu, "committee " + mode);

    bfs::current_path("..");
    bfs::remove_all("test");
}

// Committee with symmetry function derivatives on the host: the first force
// calculation of a geometry is assembled on the CPU for all members, the
// second on the GPU for all members, with the same results.
BOOST_FIXTURE_TEST_CASE(CommitteeForceAssembly_Gpu_MatchesCpu,
                        FixtureRepairDir)
{
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3_Committee", "test"));
    bfs::current_path("test");
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.setSymmetryFunctionGpuEnabled(false);
    p.readStructureFromFile();
    size_t gpu0 = 0;
    size_t cpu0 = 0;
    p.getForceAssemblyCounts(gpu0, cpu0);
    p.evaluateNNP(p.structure);
    GpuCommitteeResult const cpu = committeeResult(p.structure);
    size_t gpu1 = 0;
    size_t cpu1 = 0;
    p.getForceAssemblyCounts(gpu1, cpu1);
    BOOST_REQUIRE_EQUAL(cpu1, cpu0 + 1);
    p.calculateForces(p.structure);
    size_t gpu2 = 0;
    size_t cpu2 = 0;
    p.getForceAssemblyCounts(gpu2, cpu2);
    BOOST_REQUIRE_EQUAL(gpu2, gpu1 + 1);
    GpuCommitteeResult const gpu = committeeResult(p.structure);
    requireClose(cpu.forcesCom, gpu.forcesCom, "member force");
    requireClose(cpu.forces, gpu.forces, "force");
    requireClose(cpu.forceDisagreement, gpu.forceDisagreement,
                 "force disagreement");
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(ForceAssembly_SameIndexOtherGeometry_MatchesCpu,
                        FixtureRepairDir)
{
    // GPU force assembly topologies belong to the structure and its current
    // geometry, not to the structure index: two geometries read into the
    // same structure (same index) alternately must each give the CPU
    // forces.
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3_4G", "test"));
    bfs::current_path("test");
    {
        // Second geometry: first atom displaced.
        ifstream in("input.data");
        ofstream out("displaced.data");
        string line;
        bool first = true;
        while (getline(in, line))
        {
            vector<string> t = split(reduce(line));
            if (first && !t.empty() && t.at(0) == "atom")
            {
                t.at(1) = strpr("%.16E", stod(t.at(1)) + 0.3);
                line = "";
                for (auto const& w : t) line += w + " ";
                first = false;
            }
            out << line << "\n";
        }
    }

    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.setSymmetryFunctionGpuEnabled(false);
    for (string file : {"input.data", "displaced.data",
                        "input.data", "displaced.data"})
    {
        p.readStructureFromFile(file);
        requireGpuForceAssemblyMatchesCpu(p, file);
    }

    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_FIXTURE_TEST_CASE(ForceTopology_FreedWithDerivatives, FixtureRepairDir)
{
    // The GPU force assembly topology belongs to the structure: it is
    // freed together with the symmetry function derivatives.
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3", "test"));
    bfs::current_path("test");
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    p.setSymmetryFunctionGpuEnabled(false);
    size_t const before = GpuForceTopology::getTotalMemoryUsage();
    p.readStructureFromFile();
    p.evaluateNNP(p.structure);
    BOOST_REQUIRE_EQUAL(GpuForceTopology::getTotalMemoryUsage(), before);
    p.calculateForces(p.structure);
    BOOST_REQUIRE_GT(GpuForceTopology::getTotalMemoryUsage(), before);
    p.structure.freeAtoms(false, p.getMaxCutoffRadius());
    BOOST_REQUIRE_EQUAL(GpuForceTopology::getTotalMemoryUsage(), before);
    p.readStructureFromFile();
    p.evaluateNNP(p.structure);
    p.calculateForces(p.structure);
    BOOST_REQUIRE_GT(GpuForceTopology::getTotalMemoryUsage(), before);
    p.structure.reset();
    BOOST_REQUIRE_EQUAL(GpuForceTopology::getTotalMemoryUsage(), before);
    bfs::current_path("..");
    bfs::remove_all("test");
}

// Symmetry function values, energy and forces of the structure in
// input.data (current directory), from evaluateNNP().
struct SymmetryFunctionResult
{
    vector<double> values;
    double         energy;
    vector<double> forces;
};

SymmetryFunctionResult evaluateOnce(Prediction& p)
{
    p.readStructureFromFile();
    p.evaluateNNP(p.structure);
    SymmetryFunctionResult r;
    r.energy = p.structure.energy;
    for (auto const& a : p.structure.atoms)
    {
        r.values.insert(r.values.end(), a.G.begin(), a.G.end());
        for (size_t c = 0; c < 3; ++c) r.forces.push_back(a.f[c]);
    }
    return r;
}

// Prediction with access to the elements and the symmetry function
// derivatives on the GPU.
struct DerivativePrediction : public Prediction
{
    using Mode::elements;
    using Mode::getSymmetryFunctionDerivativesGpu;
};

// Derivatives of all symmetry functions with respect to one coordinate of
// one atom from the derivatives on the host, one atom after the other (as
// Training::collectDGdxiaAllAtoms()).
vector<double> hostDerivatives(DerivativePrediction const& p,
                               size_t                      indexAtom,
                               size_t                      component)
{
    vector<double> result;
    for (auto const& a : p.structure.atoms)
    {
        vector<double> d(a.numSymmetryFunctions, 0.0);
        for (size_t m = 0; m < a.numNeighbors; ++m)
        {
            Atom::Neighbor const& n = a.neighbors.at(m);
            if (n.index != indexAtom) continue;
            vector<size_t> const& table = p.elements.at(a.element)
                                          .getSymmetryFunctionTable()
                                          .at(n.element);
            for (size_t k = 0; k < n.dGdr.size(); ++k)
            {
                d.at(table.at(k)) += n.dGdr.at(k)[component];
            }
        }
        if (a.index == indexAtom)
        {
            for (size_t i = 0; i < d.size(); ++i)
            {
                d.at(i) += a.dGdr.at(i)[component];
            }
        }
        result.insert(result.end(), d.begin(), d.end());
    }
    return result;
}

// Symmetry functions on the GPU against the CPU (networks on the GPU in
// both cases), with the settings in the current directory. Includes the
// derivatives with respect to single coordinates (training).
void requireGpuSymmetryFunctionsMatchCpu(string const& what)
{
    DerivativePrediction p;
    p.log.writeToStdout = false;
    p.setup();
    BOOST_REQUIRE(p.isSymmetryFunctionGpuEnabled());
    SymmetryFunctionResult const gpu = evaluateOnce(p);
    // Derivatives stayed on the GPU.
    for (auto const& a : p.structure.atoms)
    {
        BOOST_REQUIRE(!a.hasSymmetryFunctionDerivatives);
        BOOST_REQUIRE(a.dGdr.empty());
    }
    // Derivatives with respect to the first and the last atom.
    size_t const last = p.structure.numAtoms - 1;
    vector<pair<size_t, size_t>> const coordinates = {{0, 0}, {0, 1}, {0, 2},
                                                      {last, 1}};
    vector<vector<double>> derivativesGpu;
    for (auto const& c : coordinates)
    {
        derivativesGpu.emplace_back();
        p.getSymmetryFunctionDerivativesGpu(p.structure, c.first, c.second,
                                            derivativesGpu.back());
    }
    // Deterministic: same results again.
    SymmetryFunctionResult const again = evaluateOnce(p);
    BOOST_REQUIRE(gpu.values == again.values);
    BOOST_REQUIRE(gpu.forces == again.forces);
    vector<double> derivativeAgain;
    p.getSymmetryFunctionDerivativesGpu(p.structure, 0, 0, derivativeAgain);
    BOOST_REQUIRE(derivativeAgain == derivativesGpu.front());
    p.setSymmetryFunctionGpuEnabled(false);
    SymmetryFunctionResult const cpu = evaluateOnce(p);
    BOOST_REQUIRE(p.structure.atoms.front().hasSymmetryFunctionDerivatives);

    requireClose(cpu.values, gpu.values, what + " symmetry function");
    requireClose({cpu.energy}, {gpu.energy}, what + " energy");
    requireClose(cpu.forces, gpu.forces, what + " force component");
    for (size_t i = 0; i < coordinates.size(); ++i)
    {
        requireClose(hostDerivatives(p, coordinates.at(i).first,
                                     coordinates.at(i).second),
                     derivativesGpu.at(i),
                     what + strpr(" dG/dx (atom %zu, component %zu)",
                                  coordinates.at(i).first,
                                  coordinates.at(i).second));
    }
}

// Examples whose symmetry function types are all available on the GPU. They
// cover both launches of the symmetry function kernel: H2O_RPBE-D3 (1080
// atoms, also used by the variants below) at or above largeLaunchAtoms (1024),
// the others below.
vector<string> const gpuSymmetryFunctionExamples = {"AlAuMgO_4G",
                                                    "Carbon_chain_4G",
                                                    "Cu2S_PBE",
                                                    "H2O_RPBE-D3",
                                                    "H2O_RPBE-D3_4G"};

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       SymmetryFunctions_Gpu_MatchesCpu,
                       bdata::make(gpuSymmetryFunctionExamples),
                       name)
{
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + name, "test"));
    bfs::current_path("test");
    requireGpuSymmetryFunctionsMatchCpu(name);
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       SymmetryFunctions_UnavailableType_FallBackToCpu,
                       bdata::make({"Anisole_SCAN",
                                    "DMABN_SCAN",
                                    "Ethylbenzene_SCAN"}),
                       name)
{
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + string(name), "test"));
    bfs::current_path("test");
    Prediction p;
    p.log.writeToStdout = false;
    p.setup();
    BOOST_REQUIRE(!p.isSymmetryFunctionGpuEnabled());
    p.readStructureFromFile();
    p.evaluateNNP(p.structure);
    BOOST_REQUIRE(p.structure.atoms.front().hasSymmetryFunctionDerivatives);
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       SymmetryFunctions_SmallCell_Gpu_MatchesCpu,
                       bdata::make({"H2O_RPBE-D3", "H2O_RPBE-D3_4G"}),
                       name)
{
    // Periodic images of each atom among its own neighbors (cell vector
    // shorter than the cutoff), see test_ForcesFiniteDifference.
    BOOST_REQUIRE(copy_directory_recursively("../../examples/nnp-predict/"
                                             + string(name), "test"));
    bfs::current_path("test");
    {
        ofstream file("input.data");
        file << "begin\n"
             << "lattice 10.0 0.0 0.0\n"
             << "lattice 0.0 10.0 0.0\n"
             << "lattice 0.0 0.0 10.0\n"
             << "atom 5.0000000 5.0000000 5.0000000 O 0.0 0.0 0.0 0.0 0.0\n"
             << "atom 4.0625069 5.3600306 6.5729116 H 0.0 0.0 0.0 0.0 0.0\n"
             << "atom 6.7495085 5.0876455 5.5389499 H 0.0 0.0 0.0 0.0 0.0\n"
             << "energy 0.0\n"
             << "charge 0.0\n"
             << "end\n";
    }
    requireGpuSymmetryFunctionsMatchCpu(string(name) + " (small cell)");
    bfs::current_path("..");
    bfs::remove_all("test");
}

// Variants of the H2O_RPBE-D3 settings covering all cutoff function types,
// all scaling types, wide angular symmetry functions, non-integer zeta and
// shifted angular symmetry functions.
vector<string> const symmetryFunctionVariants = {"cutoff 0",
                                                 "cutoff 1 0.5",
                                                 "cutoff 2",
                                                 "cutoff 3",
                                                 "cutoff 4 0.5",
                                                 "cutoff 5 0.5",
                                                 "cutoff 6 0.0",
                                                 "cutoff 7 0.5",
                                                 "cutoff 8 0.5",
                                                 "scaling none",
                                                 "scaling scale",
                                                 "scaling center",
                                                 "scaling sigma",
                                                 "wide",
                                                 "zeta rs"};

void writeVariant(string const& variant)
{
    vector<string> const v = split(variant);
    vector<string> lines;
    {
        ifstream in("input.nn");
        string line;
        while (getline(in, line)) lines.push_back(line);
    }
    ofstream out("input.nn");
    if (v.at(0) == "cutoff")
    {
        out << "cutoff_type " << v.at(1)
            << (v.size() > 2 ? " " + v.at(2) : "") << "\n";
    }
    else if (v.at(0) == "scaling" && v.at(1) == "scale")
    {
        out << "scale_symmetry_functions\n";
    }
    else if (v.at(0) == "scaling" && v.at(1) == "center")
    {
        out << "center_symmetry_functions\n";
    }
    else if (v.at(0) == "scaling" && v.at(1) == "sigma")
    {
        out << "scale_symmetry_functions_sigma\n";
    }
    for (auto const& line : lines)
    {
        vector<string> t = split(reduce(line));
        if (!t.empty() && t.at(0) == "cutoff_type" && v.at(0) == "cutoff")
        {
            continue;
        }
        if (!t.empty() && v.at(0) == "scaling" &&
            (t.at(0) == "scale_symmetry_functions" ||
             t.at(0) == "center_symmetry_functions"))
        {
            continue;
        }
        if (t.size() > 2 && t.at(0) == "symfunction_short" &&
            t.at(2) == "3")
        {
            if (v.at(0) == "wide") t.at(2) = "9";
            if (v.at(0) == "zeta")
            {
                // zeta 1 -> 1.7, 4 -> 4.3 etc. and rs = 0.5.
                t.at(7) = strpr("%.1f", stod(t.at(7)) + 0.7);
                t.resize(9);
                t.push_back("0.5");
            }
            out << "symfunction_short";
            for (size_t i = 1; i < t.size(); ++i) out << " " << t.at(i);
            out << "\n";
            continue;
        }
        out << line << "\n";
    }
}

BOOST_DATA_TEST_CASE_F(FixtureRepairDir,
                       SymmetryFunctions_Variants_Gpu_MatchesCpu,
                       bdata::make(symmetryFunctionVariants),
                       variant)
{
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3", "test"));
    bfs::current_path("test");
    writeVariant(variant);
    requireGpuSymmetryFunctionsMatchCpu(variant);
    bfs::current_path("..");
    bfs::remove_all("test");
}

BOOST_AUTO_TEST_CASE(SetupWeights_NoVisibleDevice_Throws)
{
    // The device check belongs to setting up the weights: setupGeneric()
    // alone (used by tools not evaluating networks) runs without a GPU.
    BOOST_REQUIRE_EQUAL(runWithoutGpu("WithoutGpu"), 0);
}

BOOST_AUTO_TEST_SUITE_END()

// Run only by runWithoutGpu() above, in a process without visible devices.
BOOST_AUTO_TEST_SUITE(WithoutGpu, *boost::unit_test::disabled())

BOOST_FIXTURE_TEST_CASE(SetupWeights_NoVisibleDevice_Throws,
                        FixtureRepairDir)
{
    BOOST_REQUIRE(copy_directory_recursively(
        "../../examples/nnp-predict/H2O_RPBE-D3", "nogpu"));
    bfs::current_path("nogpu");

    Prediction p;
    p.log.writeToStdout = false;
    p.initialize();
    p.loadSettingsFile("input.nn");
    BOOST_REQUIRE_NO_THROW(p.setupGeneric());
    p.setupSymmetryFunctionScaling("scaling.data");
    map<string, string> const formats {{"short", "weights.%03zu.data"}};
    BOOST_REQUIRE_THROW(p.setupNeuralNetworkWeights(formats), runtime_error);

    bfs::current_path("..");
    bfs::remove_all("nogpu");
}

BOOST_AUTO_TEST_SUITE_END()
#endif
