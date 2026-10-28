const { expect } = require("chai");
const { ethers } = require("hardhat");
const fixtures = require("./fixtures/cross_validation.json");

const SCALE = 1_000_000;
const TOLERANCE = 2;

function closeTo(actual, expected, label) {
  const diff = Math.abs(Number(actual) - Number(expected));
  expect(diff, `${label}: expected ${expected}, got ${actual}`).to.be.at.most(TOLERANCE);
}

describe("GridReputation", function () {
  let contract, participant;

  beforeEach(async function () {
    [, participant] = await ethers.getSigners();
    const Factory = await ethers.getContractFactory("GridReputation");
    contract = await Factory.deploy();
    await contract.waitForDeployment();
  });

  it("rejects submitScore from anyone other than the registered oracle (access-control fix)", async function () {
    const [, attacker] = await ethers.getSigners();
    // deployer is oracle by default; an unrelated account must be rejected,
    // including when it tries to inflate its OWN reputation.
    await expect(
      contract.connect(attacker).submitScore(attacker.address, SCALE, SCALE, 500_000, 500_000, 500_000, 500_000)
    ).to.be.revertedWith("only the registered oracle may submit scores");

    // the legitimate oracle (deployer) can still submit, and can transfer
    // the role, after which the old oracle loses access.
    const [deployer] = await ethers.getSigners();
    await contract.connect(deployer).setOracle(attacker.address);
    await expect(
      contract.connect(deployer).submitScore(attacker.address, 900_000, 900_000, 500_000, 500_000, 500_000, 500_000)
    ).to.be.revertedWith("only the registered oracle may submit scores");
    await expect(
      contract.connect(attacker).submitScore(attacker.address, 900_000, 900_000, 500_000, 500_000, 500_000, 500_000)
    ).to.not.be.reverted;
  });

  it("seeds an uninitialized participant at 0.5 and enforces weight/indicator bounds", async function () {
    expect(await contract.reputation(participant.address)).to.equal(0); // storage default
    // but the *effective* starting point (via consumerPrice at threshold boundary) reflects the 0.5 seed
    const price = await contract.consumerPrice(1_000_000, participant.address);
    expect(price).to.be.gt(1_000_000n); // below the 0.95 threshold -> surcharge applied to the 0.5 seed

    await expect(
      contract.submitScore(participant.address, 1_100_000, 0, 500_000, 500_000, 500_000, 500_000)
    ).to.be.revertedWith("indicator out of [0,1]");

    await expect(
      contract.submitScore(participant.address, 500_000, 500_000, 600_000, 500_000, 500_000, 500_000)
    ).to.be.revertedWith("w1+w2 must equal 1.0");
  });

  it("keeps reputation bounded in [0, SCALE] by construction (convexity check)", async function () {
    // Even pushing indicator1=SCALE, indicator2=0 repeatedly, reputation never leaves [0, SCALE].
    for (let i = 0; i < 5; i++) {
      await contract.submitScore(participant.address, SCALE, 0, 900_000, 100_000, 700_000, 300_000);
    }
    const r = await contract.reputation(participant.address);
    expect(r).to.be.lte(BigInt(SCALE));
    expect(r).to.be.gte(0n);
  });

  describe("cross-validation against the Python reference implementation", function () {
    for (const scenario of fixtures.grid_scenarios) {
      it(`matches Python output for scenario ${scenario.label}`, async function () {
        const tx = await contract.submitScore(
          participant.address,
          scenario.indicator1,
          scenario.indicator2,
          scenario.w1,
          scenario.w2,
          scenario.alpha,
          scenario.beta
        );
        await tx.wait();
        const newReputation = await contract.reputation(participant.address);
        closeTo(newReputation, scenario.expectedReputation, `${scenario.label} reputation`);
      });
    }
  });

  describe("gas cost measurement", function () {
    it("reports gas used for submitScore and the price views", async function () {
      const tx = await (
        await contract.submitScore(participant.address, 900_000, 850_000, 600_000, 400_000, 500_000, 500_000)
      ).wait();
      console.log("    gas: submitScore =", tx.gasUsed.toString());
      expect(tx.gasUsed).to.be.gt(0);
    });
  });
});
