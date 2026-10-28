// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title GridReputation
/// @notice On-chain moving-average aggregation + threshold pricing for the
/// grid-behaviour reputation score (Rc/Rp, src/reputation_v2.py).
///
/// Design note: the nonlinear squashing of raw physical measurements (peak
/// current, momentum deviation, etc.) into bounded [0,1] indicators is
/// computed OFF-chain, by the smart meter / DApp -- matching the base
/// paper's own description that "computations can be offloaded to edge
/// devices" (Section III-D). Solidity has no native exp()/sigmoid, and a
/// precise on-chain approximation would cost disproportionate gas for a
/// computation repeated on every transaction. What the contract provides --
/// and the part that actually needs tamper-proof, auditable execution -- is
/// the weighted combination, the moving average, and the threshold-based
/// pricing: pure integer arithmetic, exact (not approximated), cheap.
/// Because each submitted indicator is itself required to already lie in
/// [0, SCALE] and the weights sum to SCALE, the resulting score (and hence
/// the moving-average reputation) is bounded in [0, SCALE] by construction
/// -- the same convexity argument as reputation_v2.py, now enforced on-chain
/// by the require() below rather than just by Python's own arithmetic.
contract GridReputation {
    uint256 public constant SCALE = 1e6;
    uint256 public constant THRESHOLD = 950_000; // 0.95 * SCALE, Eq. 5/10's threshold

    // Access control: submitScore carries an off-chain-computed indicator
    // for an arbitrary participant address, so it must NOT be callable by
    // just anyone (least of all by the participant themselves -- that would
    // let a participant self-report their own indicator values, defeating
    // the entire point of a tamper-proof score). Only the registered oracle
    // (the trusted smart-meter/DApp process described in the paper's
    // Section IV-D architecture note) may call it. This was missing in an
    // earlier version of this contract -- caught in self-review, not by a
    // test, since every test happened to call as the same deployer account.
    address public oracle;

    event OracleTransferred(address indexed previousOracle, address indexed newOracle);

    modifier onlyOracle() {
        require(msg.sender == oracle, "only the registered oracle may submit scores");
        _;
    }

    constructor() {
        oracle = msg.sender;
        emit OracleTransferred(address(0), msg.sender);
    }

    function setOracle(address newOracle) external onlyOracle {
        require(newOracle != address(0), "oracle cannot be the zero address");
        emit OracleTransferred(oracle, newOracle);
        oracle = newOracle;
    }

    mapping(address => uint256) public reputation;
    mapping(address => bool) public initialized;

    event ScoreSubmitted(address indexed participant, uint256 indicator1, uint256 indicator2,
                          uint256 w1, uint256 w2, uint256 score);
    event ReputationUpdated(address indexed participant, uint256 newReputation);

    function _currentReputation(address participant) internal view returns (uint256) {
        return initialized[participant] ? reputation[participant] : SCALE / 2; // 0.5 seed, Section IV-A
    }

    /// @param indicator1 off-chain-squashed term 1 (e.g. current/momentum indicator), in [0, SCALE]
    /// @param indicator2 off-chain-squashed term 2 (e.g. consumption/export indicator), in [0, SCALE]
    /// @param w1 weight on indicator1; w1 + w2 must equal SCALE
    /// @param alpha weight on this session's score; alpha + beta must equal SCALE (Eq. 2)
    function submitScore(
        address participant, uint256 indicator1, uint256 indicator2,
        uint256 w1, uint256 w2, uint256 alpha, uint256 beta
    ) external onlyOracle returns (uint256 newReputation) {
        require(indicator1 <= SCALE && indicator2 <= SCALE, "indicator out of [0,1]");
        require(w1 + w2 == SCALE, "w1+w2 must equal 1.0");
        require(alpha + beta == SCALE, "alpha+beta must equal 1.0");

        uint256 score = (w1 * indicator1 + w2 * indicator2) / SCALE;
        emit ScoreSubmitted(participant, indicator1, indicator2, w1, w2, score);

        uint256 prev = _currentReputation(participant);
        newReputation = (alpha * score + beta * prev) / SCALE;
        reputation[participant] = newReputation;
        initialized[participant] = true;
        emit ReputationUpdated(participant, newReputation);
    }

    /// @notice Eq. 5-equivalent consumer threshold pricing (consumer_price_v2).
    function consumerPrice(uint256 energyPrice, address consumer) external view returns (uint256) {
        uint256 r = _currentReputation(consumer);
        if (r >= THRESHOLD) {
            return (energyPrice * (SCALE - (r - THRESHOLD))) / SCALE;
        }
        return energyPrice + (energyPrice * (THRESHOLD - r)) / SCALE;
    }

    /// @notice Eq. 10-equivalent prosumer threshold pricing (prosumer_price_v2).
    function prosumerPrice(uint256 energyPrice, address prosumer) external view returns (uint256) {
        uint256 r = _currentReputation(prosumer);
        if (r <= THRESHOLD) {
            return (energyPrice * (SCALE / 2 + r)) / SCALE;
        }
        return energyPrice;
    }
}
