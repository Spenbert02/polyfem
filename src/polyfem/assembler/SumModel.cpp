#include "SumModel.hpp"
#include "MatParams.hpp"

#include <jse/jse.h>

// #include <polyfem/basis/Basis.hpp>
// #include <polyfem/autogen/auto_elasticity_rhs.hpp>

// #include <igl/Timer.h>

namespace polyfem::assembler
{
	void SumModel::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);
		if (params.count("models") == 0)
			return;

		auto models = params["models"];
		element_types_[index] = std::vector<std::string>();

		for (const auto &model_params : models)
		{
			json model = model_params;
			if (params.contains(MATERIAL_ELEMENT_INDEX))
				model[MATERIAL_ELEMENT_INDEX] = params[MATERIAL_ELEMENT_INDEX];

			const std::string model_name = model["type"];
			if (assemblers_by_type_.find(model_name) == assemblers_by_type_.end())
			{
				const auto assembler = AssemblerUtils::make_assembler(model_name);
				assemblers_by_type_[model_name] = std::dynamic_pointer_cast<NLAssembler>(assembler);
				assert(assemblers_by_type_[model_name] != nullptr);
				assemblers_by_type_[model_name]->set_size(size());
			}
			assemblers_by_type_[model_name]->add_multimaterial(index, model, units, resources);
			element_types_[index].push_back(model_name);
		}
	}

	Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1>
	SumModel::compute_rhs(const AutodiffHessianPt &pt) const
	{
		assert(pt.size() == size());
		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1> res;
		assert(false);

		return res;
	}

	Eigen::VectorXd
	SumModel::assemble_gradient(const NonLinearAssemblerData &data) const
	{
		const auto &model_names = element_types_.at(data.vals.element_id);
		Eigen::VectorXd gradient = assemblers_by_type_.at(model_names[0])->assemble_gradient(data);
		for (size_t i = 1; i < model_names.size(); i++)
		{
			gradient += assemblers_by_type_.at(model_names[i])->assemble_gradient(data);
		}
		return gradient;
	}

	void SumModel::assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &hessian) const
	{
		const auto &model_names = element_types_.at(data.vals.element_id);
		assemblers_by_type_.at(model_names[0])->assemble_hessian(data, hessian);
		LocalHessian contribution;
		for (size_t i = 1; i < model_names.size(); ++i)
		{
			assemblers_by_type_.at(model_names[i])->assemble_hessian(data, contribution);
			hessian.visit([&](auto &H) {
				contribution.visit([&](const auto &term) { H += term; });
			});
		}
	}

	double SumModel::compute_energy(const NonLinearAssemblerData &data) const
	{
		const auto &model_names = element_types_.at(data.vals.element_id);
		double energy = assemblers_by_type_.at(model_names[0])->compute_energy(data);
		for (size_t i = 1; i < model_names.size(); i++)
		{
			energy += assemblers_by_type_.at(model_names[i])->compute_energy(data);
		}
		return energy;
	}

	void SumModel::assign_stress_tensor(
		const OutputData &data,
		const int all_size,
		const ElasticityTensorType &type,
		Eigen::MatrixXd &all,
		const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &)> &fun) const
	{
		all.resize(data.local_pts.rows(), all_size);
		all.setZero();

		Eigen::MatrixXd tmp;
		const auto &model_names = element_types_.at(data.el_id);

		if (type == ElasticityTensorType::F)
		{
			std::dynamic_pointer_cast<assembler::ElasticityAssembler>(assemblers_by_type_.at(model_names[0]))
				->assign_stress_tensor(data, all_size, type, all, fun);
			return;
		}

		for (const auto &model : model_names)
		{
			const auto &assembler = assemblers_by_type_.at(model);
			std::dynamic_pointer_cast<assembler::ElasticityNLAssembler>(assembler)->assign_stress_tensor(data, all_size, type, tmp, fun);
			all += tmp;
		}
	}

	void SumModel::compute_output_values(const OutputData &data,
										 std::vector<NamedMatrix> *scalar, std::vector<NamedMatrix> *tensor) const
	{
		if (!scalar && !tensor)
			return;
		// only the models listed for this element contribute (see add_multimaterial)
		const auto &model_names = element_types_.at(data.el_id);
		assert(!model_names.empty());
		std::vector<NamedMatrix> scalar_part, tensor_part;
		for (size_t i = 0; i < model_names.size(); ++i)
		{
			const auto material = std::dynamic_pointer_cast<ElasticityAssembler>(assemblers_by_type_.at(model_names[i]));
			material->compute_output_values(data, scalar ? &scalar_part : nullptr, tensor ? &tensor_part : nullptr);
			if (scalar)
			{
				if (i == 0)
					*scalar = std::move(scalar_part);
				else
					for (size_t k = 0; k < scalar_part.size(); ++k)
						(*scalar)[k].second += scalar_part[k].second;
			}
			if (tensor)
			{
				if (i == 0)
					*tensor = std::move(tensor_part);
				else
					for (size_t k = 0; k < tensor_part.size(); ++k)
						if (tensor_part[k].first != "F")
							(*tensor)[k].second += tensor_part[k].second;
			}
		}
	}

	std::map<std::string, Assembler::ParamFunc> SumModel::parameters() const
	{
		std::map<std::string, Assembler::ParamFunc> params;
		for (const auto &[model_name, a] : assemblers_by_type_)
		{
			for (const auto &[param_name, func] : a->parameters())
			{
				const std::string full_name = model_name + "/" + param_name;
				params[full_name] = [this, model_name, func](const RowVectorNd &uv, const RowVectorNd &p, double t, int e) {
					const auto it = element_types_.find(e);
					if (it == element_types_.end() || std::find(it->second.begin(), it->second.end(), model_name) == it->second.end())
						return 0.0;
					return func(uv, p, t, e);
				};
			}
		}
		return params;
	}
} // namespace polyfem::assembler
